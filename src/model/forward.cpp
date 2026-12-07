#include <cmath>
#include "model/forward.h"
#include "kernels/fast_prefill.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/mtp/mtp.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/prefill_prof.h"
#include "kernels/vision/vision.h"
#include "model/step_kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

k::Fp8RowWeight fp8(const Fp8Weight& w) { return {w.codes, w.scales, w.n, w.k}; }
k::Bf16Weight bf16(const Bf16Weight& w) { return {w.data, w.n, w.k}; }

}  // namespace

Forward::Forward(const ForwardContext& ctx) : ctx_(ctx) {
    if (!ctx_.weights || !ctx_.state || !ctx_.ws || !ctx_.cublas) {
        throw std::invalid_argument("Forward: weights, state, workspace and cublas are required");
    }
    if (ctx_.dense_bf16 && !ctx_.weights->has_bf16()) {
        throw std::invalid_argument("Forward: dense_bf16 requires BF16 weight copies");
    }
    if (ctx_.bg_stream) {
        check(cudaEventCreateWithFlags(&bg_fork_, cudaEventDisableTiming), "bg fork event");
        check(cudaEventCreateWithFlags(&bg_join_, cudaEventDisableTiming), "bg join event");
        check(cudaEventCreateWithFlags(&ctx_fork_, cudaEventDisableTiming), "ctx fork event");
        check(cudaEventCreateWithFlags(&ctx_join_, cudaEventDisableTiming), "ctx join event");
    }
    if (ctx_.aux_stream && !ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8) {
        check(cudaEventCreateWithFlags(&aux_fork_, cudaEventDisableTiming), "aux fork event");
        check(cudaEventCreateWithFlags(&aux_join_, cudaEventDisableTiming), "aux join event");
    }
}

Forward::~Forward() {
    if (bg_fork_) cudaEventDestroy(bg_fork_);
    if (bg_join_) cudaEventDestroy(bg_join_);
    if (aux_fork_) cudaEventDestroy(aux_fork_);
    if (aux_join_) cudaEventDestroy(aux_join_);
    if (ctx_fork_) cudaEventDestroy(ctx_fork_);
    if (ctx_join_) cudaEventDestroy(ctx_join_);
}

cudaStream_t Forward::fork_background(cudaStream_t s) {
    if (!bg_fork_) return nullptr;
    check(cudaEventRecord(bg_fork_, s), "bg fork");
    check(cudaStreamWaitEvent(ctx_.bg_stream, bg_fork_, 0), "bg fork wait");
    bg_pending_ = true;
    return ctx_.bg_stream;
}

void Forward::join_background(cudaStream_t s) {
    if (!bg_pending_) return;
    check(cudaEventRecord(bg_join_, ctx_.bg_stream), "bg join");
    check(cudaStreamWaitEvent(s, bg_join_, 0), "bg join wait");
    bg_pending_ = false;
}

cudaStream_t Forward::fork_aux(const StepIo& io, cudaStream_t s) {
    if (!aux_fork_ || io.pass == Pass::Prefill) return nullptr;
    check(cudaEventRecord(aux_fork_, s), "aux fork");
    check(cudaStreamWaitEvent(ctx_.aux_stream, aux_fork_, 0), "aux fork wait");
    return ctx_.aux_stream;
}

void Forward::join_aux(cudaStream_t s) {
    check(cudaEventRecord(aux_join_, ctx_.aux_stream), "aux join");
    check(cudaStreamWaitEvent(s, aux_join_, 0), "aux join wait");
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (ctx_.dense_bf16) {
        k::linear_bf16(x, T, {w.bf16, w.n, w.k}, ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        static const int kA8PrefillMode = [] {
            const char* v = std::getenv("PICKLE_A8_PREFILL");
            return (v && *v) ? std::atoi(v) : 2;  // 0=off, 1=clean(512/2048/4096), 2=all(+GR 256/8192)
        }();
        const bool fast_a8 = kA8PrefillMode > 0 && k::fast_prefill(T) && w.n != dims::kVocab &&
                             (w.k == 2048 || w.k == 4096 || w.k == 512 ||
                              (kA8PrefillMode >= 2 && (w.k == 256 || w.k == 8192)));
        const k::Fp8LinearPath path =
            fast_a8 ? k::Fp8LinearPath::A8
                    : (w.n == dims::kVocab ? k::Fp8LinearPath::Auto : ctx_.fp8_path);
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, path);
    }
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::linear_bf16(x, T, bf16(w), ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::embed(const StepIo& io, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, io.T, ws.X, nullptr, s);
    if (io.vision_count > 0 && io.vision_embeds != nullptr && io.vision_chunk_pos != nullptr) {
        k::vision_embed_scatter(io.vision_embeds, io.vision_chunk_pos, io.vision_count, ws.X, s);
    }
}

void Forward::gr_front(const float* X, int32_t T, const float* hc_norm,
                       const __nv_bfloat16* inject, const Fp8Weight& down, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    // PICKLE_DELTA_GR_SLICE=<max T> (default 0 = off): small prefill chunks above 16 tokens run
    // the fused decode/verify front (gr_norm_down) in 16-token slices instead of gr_norm + the
    // A16 [256 x 8192] GEMM, whose narrow-N tile grid (8 CTAs up to T = 64, K = 8192 serial)
    // costs ~55 us per call (~4.5 ms per small chunk, 80 calls). gr_norm_down's per-token
    // results do not depend on the slice width, so every token of the chunk gets exactly the
    // numbers a decode/verify step gives it (versus gr_norm + linear only FP32 summation order
    // differs).
    static const int32_t kGrSliceMax = [] {
        const char* e = std::getenv("PICKLE_DELTA_GR_SLICE");
        return (e != nullptr && e[0] != '\0') ? int32_t(std::atoi(e)) : 0;
    }();
    if (!ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8 &&
        (T <= k::kGrNormDownMaxTokens || T <= kGrSliceMax)) {
        for (int32_t o = 0; o < T; o += k::kGrNormDownMaxTokens) {
            const int32_t n = std::min<int32_t>(k::kGrNormDownMaxTokens, T - o);
            k::gr_norm_down(X + std::size_t(o) * dims::kStreamHidden, n, hc_norm, inject,
                            down.codes, down.scales, ws.Xn + std::size_t(o) * dims::kStreamHidden,
                            inject ? ws.inj + std::size_t(o) * dims::kStreams : nullptr,
                            ws.r + std::size_t(o) * dims::kGrLowRankPadded, s);
        }
        return;
    }
    k::gr_norm(X, T, hc_norm, inject, ws.Xn, inject ? ws.inj : nullptr, s);
    dense(ws.Xn, T, down, k::linear_silu_quarter(ws.r), s);
}

void Forward::gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    gr_front(X, T, w.hc_norm.data, w.inject.data, w.down, s);
    dense(ws.r, T, w.up, k::linear_gr_mix(ws.mix, ws.Xn), s);
}

void Forward::final_mixer(const MixerWeights& w, const float* X, int32_t rows,
                          __nv_bfloat16* mix_out, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    gr_front(X, rows, w.hc_norm.data, nullptr, w.down, s);
    dense(ws.r, rows, w.up, k::linear_gr_mix(mix_out, ws.Xn), s);
}

void Forward::lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head: too many rows");
    // Screened NVFP4 proxy head (PICKLE_LM_SCREEN): decode widths only; the proxy is built at
    // load when the gate is on. Non-candidate columns keep proxy values; candidates are rescored
    // exactly from the FP8 weights (kernels/head/screen.cu).
    if (rows <= k::kLmScreenRows && ctx_.weights->lm_screen_proxy().codes != nullptr) {
        k::lm_head_screen(ctx_.weights->lm_screen_proxy(), ctx_.weights->lm_head(), mix, rows,
                          logits, const_cast<k::LmScreenWs*>(&ctx_.weights->lm_screen_ws()),
                          k::lm_screen_delta(), k::lm_screen_cap(), s);
        // PICKLE_LM_DUMP=<path>: append per-row argmax / top-4 / deviation stats of the screened
        // head vs the production FP8 head for the first 64 calls (debug builds and benches).
        const char* dump = std::getenv("PICKLE_LM_DUMP");
        if (dump != nullptr && dump[0] != '\0') {
            static std::atomic<int> n{0};
            if (n.fetch_add(1) < 64) {
                std::vector<float> rl(size_t(rows) * dims::kVocab), ol(size_t(rows) * dims::kVocab);
                DeviceBuffer rb(rl.size() * sizeof(float));
                dense(mix, rows, ctx_.weights->lm_head(),
                      k::linear_store_f32(static_cast<float*>(rb.p)), s);
                cudaStreamSynchronize(s);
                cudaMemcpy(rl.data(), rb.p, rl.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(ol.data(), logits, ol.size() * sizeof(float), cudaMemcpyDeviceToHost);
                std::FILE* f = std::fopen(dump, "a");
                for (int t = 0; t < rows; ++t) {
                    const float* r = rl.data() + size_t(t) * dims::kVocab;
                    const float* o = ol.data() + size_t(t) * dims::kVocab;
                    int ram = 0, oam = 0;
                    float rowmax = 0.0f;
                    for (int i = 0; i < dims::kVocab; ++i) {
                        if (r[i] > r[ram]) ram = i;
                        if (o[i] > o[oam]) oam = i;
                        rowmax = std::max(rowmax, std::fabs(r[i]));
                    }
                    int nbig = 0;
                    for (int i = 0; i < dims::kVocab; ++i)
                        if (std::fabs(o[i] - r[i]) > 0.05f * rowmax) ++nbig;
                    auto top4 = [](const float* v) {
                        std::vector<std::pair<float, int>> all(dims::kVocab);
                        for (int i = 0; i < dims::kVocab; ++i) all[i] = {v[i], i};
                        std::partial_sort(all.begin(), all.begin() + 4, all.end(),
                                          [](auto& a, auto& b) {
                                              return a.first != b.first ? a.first > b.first
                                                                        : a.second < b.second;
                                          });
                        std::string s;
                        for (int i = 0; i < 4; ++i)
                            s += "(" + std::to_string(all[i].second) + "," +
                                 std::to_string(all[i].first) + ")";
                        return s;
                    };
                    if (f != nullptr)
                        std::fprintf(f,
                                     "call %d t %d: ref_am=%d out_am=%d nbig=%d | ref %s | out %s\n",
                                     n.load(), t, ram, oam, nbig, top4(r).c_str(), top4(o).c_str());
                }
                if (f != nullptr) std::fclose(f);
            }
        }
        return;
    }
    dense(mix, rows, ctx_.weights->lm_head(), k::linear_store_f32(logits), s);
    // PICKLE_LMHEAD_HDUMP=<path> (diagnostic, sup-lmhead-lora): append the input hidden (BF16
    // [2048]) and the full FP32 logits ([vocab]) of the first PICKLE_LMHEAD_HDUMP_ROWS (256) rows
    // that take the full head, for an offline FP32 check of W'·h (bench/lmhead_lora_check.py).
    static const char* hdump = std::getenv("PICKLE_LMHEAD_HDUMP");
    if (hdump != nullptr && hdump[0] != '\0') {
        static const int cap = [] {
            const char* v = std::getenv("PICKLE_LMHEAD_HDUMP_ROWS");
            return v != nullptr ? std::atoi(v) : 256;
        }();
        static int done = 0;
        if (done < cap) {
            const int take = std::min(rows, cap - done);
            std::vector<std::uint16_t> hm(size_t(take) * dims::kHidden);
            std::vector<float> lg(size_t(take) * dims::kVocab);
            cudaStreamSynchronize(s);
            cudaMemcpy(hm.data(), mix, hm.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(lg.data(), logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (std::FILE* f = std::fopen(hdump, "ab")) {
                for (int t = 0; t < take; ++t) {
                    std::fwrite(hm.data() + size_t(t) * dims::kHidden, 2, dims::kHidden, f);
                    std::fwrite(lg.data() + size_t(t) * dims::kVocab, 4, dims::kVocab, f);
                }
                std::fclose(f);
            }
            done += take;
        }
    }
}

void Forward::draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("draft_head: too many rows");
    if (!ctx_.weights->draft_head().codes) throw std::logic_error("draft_head: no draft vocabulary");
    dense(mix, rows, ctx_.weights->draft_head(), k::linear_store_f32(logits), s);
}

void Forward::ple(const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    k::ple_dequant(ctx_.ple_rows, io.T, ctx_.ple_weight_scale, ws.E, s);
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), aux);
    }
    dense(ws.E, io.T, w.key, k::linear_store_bf16(ws.K), s);
    if (aux) {
        join_aux(s);
    } else {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), s);
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(), ws.c_record, io.T,
               /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
}

void Forward::gdn(int32_t l, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    ModelState& st      = *ctx_.state;
    const GdnWeights& w = ctx_.weights->layer(l).gdn;
    const int32_t gi    = dims::gdn_index(l);
    const int32_t T     = io.T;
    auto& prof        = PrefillProfiler::get();
    const bool prof_on = prof.on() && io.pass == Pass::Prefill;
    const bool fused_ab = T <= dims::kMaxStepTokens && io.pass != Pass::Prefill;
    // Wezter inline'd gdn.ab at T=1 and T>=7 (aux barriers cost more than overlap, -20us at T=8 on
    // his box). On ours it LOST: at T=1 the GPU is not saturated and the aux-stream overlap hides the
    // gating latency. aidator real 712.9 (inline on) -> 852.1 (off, +3.2% over the old 825.3 best);
    // desktop same-day 605.4 -> 684.8. Keep the fuse, drop the inline. PICKLE_GDN_INLINE=1 re-enables.
    static const bool kGdnInline = [] {
        const char* v = std::getenv("PICKLE_GDN_INLINE");
        return v != nullptr && v[0] == '1';
    }();
    const cudaStream_t aux = (fused_ab && kGdnInline && (T == 1 || T >= 7)) ? nullptr : fork_aux(io, s);
    if (aux) {
        if (fused_ab) {
            k::gdn_ab_gating_decode(ws.mix, w.ab.data, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, aux);
        } else {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), aux);
            k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, aux);
        }
    }
    if (prof_on) prof.mark(s, "gdn_gemm_qkvz");
    dense(ws.mix, T, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
    if (prof_on) prof.mark_end(s, "gdn_gemm_qkvz");
    if (!aux) {
        if (fused_ab) {
            k::gdn_ab_gating_decode(ws.mix, w.ab.data, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        } else {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        }
    }
    switch (io.pass) {
    case Pass::Prefill:
        if (prof_on) prof.mark(s, "gdn_conv");
        k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi), st.gdn_conv(gi), ws.conv_out, T, s);
        if (prof_on) prof.mark_end(s, "gdn_conv");
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        if (prof_on) prof.mark(s, "gdn_recur");
        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi), st.gdn_recurrent(gi),
                       ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s);
        if (prof_on) prof.mark_end(s, "gdn_recur");
        break;
    case Pass::Decode:
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
        if (aux) join_aux(s);
        else if (!fused_ab) k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                ws.core, s);
        break;
    case Pass::Verify:
        k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(),
                           st.gdn_records(), T, ws.conv_out, s);
        if (aux) join_aux(s);
        else if (!fused_ab) k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                st.gdn_records(), T, ws.core, s);
        break;
    }
    if (prof_on) prof.mark(s, "gdn_out_norm");
    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, w.norm.data,
                    ws.normed, T, s);
    if (prof_on) prof.mark_end(s, "gdn_out_norm");
    const bool ablate_attn = ctx_.ablation && ctx_.ablation->dir_attn && ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> l) & 1ull));
    if (prof_on) prof.mark(s, "gdn_out_gemm");
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "gdn ablate zero");
        dense(ws.normed, T, w.out, k::linear_gr_write(ws.X_mtp, ws.inj), s);
        step_ablate_delta_add(
            ws.X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_attn + l, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + l : nullptr);
    } else {
        dense(ws.normed, T, w.out, k::linear_gr_write(ws.X, ws.inj), s);
    }
    if (prof_on) prof.mark_end(s, "gdn_out_gemm");
}

void Forward::qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
                  cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    const int32_t T         = io.T;
    const int32_t max_blocks = io.pass == Pass::Prefill
                                   ? std::max<int32_t>(1, (io.last_position + 1) / 4)
                                   : ctx_.state->max_blocks();
    auto& prof        = PrefillProfiler::get();
    const bool prof_on = prof.on() && io.pass == Pass::Prefill;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        if (prof_on) prof.mark(aux, "qsa_indexer");
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, aux);
        if (prof_on) prof.mark_end(aux, "qsa_indexer");
    }
    if (prof_on) prof.mark(s, "qsa_gemm_qkv");
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (prof_on) prof.mark_end(s, "qsa_gemm_qkv");
    if (!aux) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.mrope_pos, io.mrope_ld, io.rope_delta_dev);
    if (aux) {
        join_aux(s);
    } else {
        if (prof_on) prof.mark(s, "qsa_indexer");
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s);
        if (prof_on) prof.mark_end(s, "qsa_indexer");
    }
    static const bool dump_all = std::getenv("QW_SEL_DUMP_ALL") != nullptr;
    if (io.pass != Pass::Prefill || dump_all) {
        static std::FILE* sel_dump = [] {
            const char* p = std::getenv("QW_SEL_DUMP");
            return p ? std::fopen(p, "wb") : nullptr;
        }();
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(s, &cap));  // captured graphs: the kernels do not run yet
        if (sel_dump && cap == cudaStreamCaptureStatusNone) {
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<int32_t> buf(std::size_t(3 + 2 * T + T * dims::kIndexerTopBlocks));
            buf[0] = cache; buf[1] = T; buf[2] = int32_t(io.pass);
            CUDA_CHECK(cudaMemcpy(buf.data() + 3, io.positions, std::size_t(T) * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf.data() + 3 + T, ws.counts, std::size_t(T) * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf.data() + 3 + 2 * T, ws.selected,
                                  std::size_t(T) * dims::kIndexerTopBlocks * 4, cudaMemcpyDeviceToHost));
            std::fwrite(buf.data(), 4, buf.size(), sel_dump);
            std::fflush(sel_dump);
        }
    }
    // RAM tier (PICKLE_RAM_KV): gather the cold pages this step needs into VRAM before attention
    // reads them (after selection and append, so the mirror holds every token of this step). The
    // eager prefill skips the launch entirely while the whole chunk is inside the hot prefix;
    // captured passes always launch and exit per query on the device.
    if (st.kv.tier.table != nullptr &&
        (io.pass != Pass::Prefill ||
         io.last_position >= st.kv.tier.hot_pages * k::kPagedKVPageSize)) {
        k::qsa_ram_gather(st.kv, ws.selected, ws.counts, io.positions, T, s);
        static const bool tier_dbg = std::getenv("PICKLE_TIER_RES") != nullptr;
        if (tier_dbg) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(s, &cap));  // captured graphs: the kernels do not run yet
            if (cap != cudaStreamCaptureStatusNone) { /* skip the host dump while capturing */ }
            else {
            CUDA_CHECK(cudaStreamSynchronize(s));
            const std::int32_t cap_pages = st.kv.tier.cap_pages;
            static thread_local std::vector<std::int32_t> counts;
            static thread_local std::vector<std::int32_t> table;
            static thread_local std::vector<std::int32_t> owner;
            static thread_local std::vector<std::int32_t> selected;
            static thread_local std::vector<std::int32_t> pos;
            const std::int32_t cache_pages = st.kv.tier.cache_pages;
            counts.assign(std::size_t(T), 0);
            table.assign(std::size_t(cap_pages), 0);
            owner.assign(std::size_t(cache_pages), 0);
            selected.assign(std::size_t(T) * dims::kIndexerTopBlocks, 0);
            pos.assign(std::size_t(T), 0);
            CUDA_CHECK(cudaMemcpy(counts.data(), ws.counts, std::size_t(T) * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(selected.data(), ws.selected,
                                  std::size_t(T) * dims::kIndexerTopBlocks * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(table.data(), st.kv.tier.table, std::size_t(cap_pages) * 4,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(owner.data(), st.kv.tier.owner, std::size_t(cache_pages) * 4,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pos.data(), io.positions, std::size_t(T) * 4, cudaMemcpyDeviceToHost));
            std::int32_t cursor_v = 0;
            CUDA_CHECK(cudaMemcpy(&cursor_v, st.kv.tier.cursor, 4, cudaMemcpyDeviceToHost));
            std::vector<std::uint32_t> touched((std::size_t(cap_pages) + 31) / 32, 0);
            CUDA_CHECK(cudaMemcpy(touched.data(), st.kv.tier.touched,
                                  touched.size() * 4, cudaMemcpyDeviceToHost));
            int touched_n = 0;
            for (std::uint32_t w : touched) touched_n += __builtin_popcount(static_cast<int>(w));
            std::string bad;
            const std::int32_t hot = st.kv.tier.hot_pages;
            for (std::int32_t t = 0; t < T && bad.empty(); ++t) {
                for (std::int32_t i = 0; i < counts[t] && bad.empty(); ++i) {
                    const std::int32_t q = (selected[std::size_t(t) * dims::kIndexerTopBlocks + i]
                                            << 2) >> 6;  // block -> position -> page
                    if (q >= hot && q < cap_pages && table[q] < 0)
                        bad = "selected page " + std::to_string(q) + " of query " + std::to_string(t) +
                              " is not resident";
                    else if (q >= hot && q < cap_pages && owner[table[q] - hot] != q)
                        bad = "selected page " + std::to_string(q) + " of query " + std::to_string(t) +
                              " slot stolen (owner=" + std::to_string(owner[table[q] - hot]) + ")";
                }
                const std::int32_t p = pos[t];
                const std::int32_t nb = (io.last_position + 1) / 4;
                for (std::int32_t q = (nb * 4) >> 6; q <= (p >> 6) && bad.empty(); ++q) {
                    if (q >= hot && q < cap_pages && table[q] < 0)
                        bad = "tail page " + std::to_string(q) + " of query " + std::to_string(t) +
                              " is not resident";
                }
            }
            if (!bad.empty())
                std::fprintf(stderr, "[tier] cache %d layer %d: %s (cursor=%d touched=%d)\n", cache,
                             layer_idx, bad.c_str(), cursor_v, touched_n);
            }  // end: skip the host dump while the stream is capturing
        }
    }
    if (prof_on) prof.mark(s, "qsa_attn");
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s);
    if (prof_on) prof.mark_end(s, "qsa_attn");
    static const bool tier_sent = std::getenv("PICKLE_TIER_SENT") != nullptr;
    if (tier_sent && io.pass == Pass::Prefill) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        // Is the query itself already NaN (came from X) or does attention make it NaN?
        {
            std::vector<__nv_bfloat16> qrow(std::size_t(dims::kQsaAttnOut));
            CUDA_CHECK(cudaMemcpy(qrow.data(), ws.q + std::size_t(53) * dims::kQsaAttnOut,
                                  std::size_t(dims::kQsaAttnOut) * 2, cudaMemcpyDeviceToHost));
            int qnan = 0;
            for (const __nv_bfloat16 v : qrow) qnan += std::isnan(static_cast<float>(v));
            std::fprintf(stderr, "[tier] cache %d layer %d: Q row53 nan=%d first=%g\n", cache,
                         layer_idx, qnan, static_cast<float>(qrow[0]));
        }
        std::vector<__nv_bfloat16> row(std::size_t(dims::kQsaAttnOut));
        CUDA_CHECK(cudaMemcpy(row.data(), ws.attn + std::size_t(53) * dims::kQsaAttnOut,
                              std::size_t(dims::kQsaAttnOut) * 2, cudaMemcpyDeviceToHost));
        int nan = 0;
        for (const __nv_bfloat16 v : row) nan += std::isnan(static_cast<float>(v));
        if (nan > 0) {
            std::fprintf(stderr, "[tier] cache %d layer %d: attn row53 nan=%d first=%g\n", cache,
                         layer_idx, nan, static_cast<float>(row[0]));
            const std::vector<std::int32_t> sentinel = ctx_.state->debug_mirror_sentinel_pages(cache);
            std::fprintf(stderr, "[tier] cache %d: %zu mirror pages never written\n", cache,
                         sentinel.size());
            for (std::size_t j = 0; j < std::size_t(8) && j < sentinel.size(); ++j)
                std::fprintf(stderr, "[tier]   unwritten page %d\n", sentinel[j]);
        }
    }
    const bool ablate_attn = layer_idx >= 0 && ctx_.ablation && ctx_.ablation->dir_attn &&
                             ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> layer_idx) & 1ull));
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "qsa ablate zero");
        dense(ws.attn, T, w.o, k::linear_gr_write(ws.X_mtp, ws.inj), s);
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(layer_idx) * dims::kHidden,
            ctx_.ablation->w_attn + layer_idx, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(layer_idx) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + layer_idx : nullptr);
    } else {
        if (prof_on) prof.mark(s, "qsa_gemm_o");
        dense(ws.attn, T, w.o, k::linear_gr_write(X, ws.inj), s);
        if (prof_on) prof.mark_end(s, "qsa_gemm_o");
    }
    static const bool tier_dbg3 = std::getenv("PICKLE_TIER_DEBUG") != nullptr;
    if (tier_dbg3 && io.pass == Pass::Prefill) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> xrow{std::size_t(dims::kStreamHidden)};
        CUDA_CHECK(cudaMemcpy(xrow.data(), X + std::size_t(53) * dims::kStreamHidden,
                              std::size_t(dims::kStreamHidden) * 4, cudaMemcpyDeviceToHost));
        int xnan = 0;
        for (const float v : xrow) xnan += std::isnan(v);
        std::fprintf(stderr, "[tier] cache %d layer %d: X-after-attention row53 nan=%d first=%g\n",
                     cache, layer_idx, xnan, static_cast<double>(xrow[0]));
    }
}

void Forward::moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    const int32_t T = io.T;
    const bool mtp = l < 0;
    const k::Nvfp4Experts& exp = mtp ? ctx_.weights->mtp().experts : ctx_.weights->layer(l).experts;
    const bool ablate_mlp =
        !mtp && ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
        (io.pass != Pass::Prefill || ((ctx_.ablation->mlp_mask >> l) & 1ull));
    float* target_X = X;
    if (ablate_mlp) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "moe ablate zero");
        target_X = ws.X_mtp;
    }
    auto& prof = PrefillProfiler::get();
    const bool prof_moe = prof.on() && io.pass == Pass::Prefill;
    static const bool dbg_pre = std::getenv("PICKLE_MOE_DEBUG") != nullptr;
    if (dbg_pre && io.pass == Pass::Prefill && (l == 15 || l == 19 || l == 23)) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        static thread_local std::vector<__nv_bfloat16> xn{std::size_t(dims::kStreamHidden)};
        static thread_local std::vector<__nv_bfloat16> rr{std::size_t(dims::kGrLowRankPadded)};
        static thread_local std::vector<__nv_bfloat16> mr{std::size_t(dims::kHidden)};
        CUDA_CHECK(cudaMemcpy(xn.data(), ws.Xn + std::size_t(53) * dims::kStreamHidden,
                              std::size_t(dims::kStreamHidden) * 2, cudaMemcpyDeviceToHost));
        int xnan = 0;
        for (const __nv_bfloat16 v : xn) xnan += std::isnan(static_cast<float>(v));
        const int rnan = 0, mnan = 0;
        std::fprintf(stderr, "[moe] layer=%d T=%d row53 nan: Xn=%d r=%d mix=%d | first %g %g %g\n",
                     l, T, xnan, rnan, mnan, static_cast<double>(static_cast<float>(xn[0])),
                     static_cast<double>(static_cast<float>(rr[0])),
                     static_cast<double>(static_cast<float>(mr[0])));
        (void)0;
    }
    if (prof_moe) prof.mark(s, "moe");
    if (prof_moe) prof.mark(s, "moe_router");
    dense(ws.mix, T, w.router, k::linear_store_f32(ws.router), s);
    if (prof_moe) prof.mark_end(s, "moe_router");
    if (io.pass == Pass::Prefill) {
        if (prof_moe) prof.mark(s, "moe_shared");
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), s);
        dense(ws.shared_h, T, w.shared_down,
              k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows), s);
        if (prof_moe) prof.mark_end(s, "moe_shared");
        if (prof_moe) prof.mark(s, "moe_experts");
        static const bool dbg_moe = std::getenv("PICKLE_MOE_DEBUG") != nullptr;
        if (dbg_moe) std::fprintf(stderr, "[moe] layer=%d T=%d\n", l, T);
        k::moe_prefill(ws.mix, ws.router, dims::kRouterRows, T, exp, ws.y_shared, ws.inj, target_X,
                       ws.moe_prefill, s);
        if (prof_moe) prof.mark_end(s, "moe_experts");
    } else {
        // PICKLE_MOE_SHARED_FUSE (default 0): the shared expert loses its own aux-stream launch.
        // Its gate|up SwiGLU runs on the main stream (PDL-chained, so no fork/join events) and its
        // [2048,512] down projection rides inside moe_down_combine_decode: each tile's CTA computes
        // the 16 channels its epilogue needs and keeps them in shared memory, so y_shared never
        // goes through DRAM on the decode path. Gate off = the old aux-stream GEMV + join.
        static const bool fuse_shared = [] {
            const char* e = std::getenv("PICKLE_MOE_SHARED_FUSE");
            return e && std::atoi(e) != 0;
        }();
        const bool fuse_sh = fuse_shared && !ctx_.dense_bf16 && w.shared_down.codes &&
                             w.shared_down.scales;
        const cudaStream_t aux    = fuse_sh ? nullptr : fork_aux(io, s);
        const cudaStream_t shared = aux ? aux : s;
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
        k::MoeSharedDown shd{};
        if (fuse_sh) {
            shd = {w.shared_down.codes, w.shared_down.scales, ws.shared_h,
                   ws.router + dims::kExperts, dims::kRouterRows};
        } else {
            dense(ws.shared_h, T, w.shared_down,
                  k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows),
                  shared);
        }
        k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts,
                            s);
        k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, exp, ws.moe_decode.act, /*pdl=*/true, s);
        if (aux) join_aux(s);
        k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts, exp,
                                   fuse_sh ? nullptr : ws.y_shared, ws.inj, target_X,
                                   ws.moe_decode.ypart, ws.moe_decode.done, /*pdl=*/!ablate_mlp, s,
                                   shd);
    }
    if (prof_moe) prof.mark_end(s, "moe");
    if (ablate_mlp) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_mlp + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_mlp + l, T, s,
            ctx_.ablation->dir2_mlp ? ctx_.ablation->dir2_mlp + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_mlp ? ctx_.ablation->w2_mlp + l : nullptr);
    }
}

void Forward::layer(int32_t l, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    auto& prof        = PrefillProfiler::get();
    const bool prof_on = prof.on() && io.pass == Pass::Prefill;
    if (l == dims::kPleLayer) ple(io, s);
    if (prof_on) prof.mark(s, "gr_read");
    gr_read(L.attn_gr, ws.X, io.T, s);
    if (prof_on) prof.mark_end(s, "gr_read");
    if (ctx_.dflash && ctx_.dflash->loaded()) {
        const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
        if (tap_slot >= 0) {
            const int32_t row_off = std::max<int32_t>(0, io.T - ws.dflash_max_ctx_rows);
            if (prof_on) prof.mark(s, "dflash_tap");
            k::dflash_capture_tap(ws.mix, io.T, row_off, tap_slot, ws.dflash_feat, s);
            if (prof_on) prof.mark_end(s, "dflash_tap");
        }
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook attn");
        gr_read_hook_(l, 0, io.T);
    }
    if (prof_on) prof.mark(s, L.qsa ? "attn_qsa" : "attn_gdn");
    if (L.qsa) {
        qsa(L.attn, dims::qsa_index(l), l, ws.X, io, s);
    } else {
        gdn(l, io, s);
    }
    if (prof_on) prof.mark_end(s, L.qsa ? "attn_qsa" : "attn_gdn");
    if (prof_on) prof.mark(s, "gr_read");
    gr_read(L.mlp_gr, ws.X, io.T, s);
    if (prof_on) prof.mark_end(s, "gr_read");
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook mlp");
        gr_read_hook_(l, 1, io.T);
    }
    moe(L.moe, l, ws.X, io, s);
}

void Forward::mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    const QsaWeights& w    = m.attn;
    const cudaStream_t aux2 = fork_aux(io, s);
    if (aux2) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux2);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux2, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux2) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.mrope_pos, io.mrope_ld, io.rope_delta_dev);
    if (aux2) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
    }
}

void Forward::mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    const QsaWeights& w     = m.attn;
    const int32_t max_blocks = ctx_.state->max_blocks();
    k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, 1, max_blocks, ws.score_ws,
                          ws.score_ws_bytes, ws.selected, ws.counts, s);
    if (st.kv.tier.table != nullptr) {
        k::qsa_ram_gather(st.kv, ws.selected, ws.counts, io.positions, 1, s);
    }
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, 1, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s);
    dense(ws.attn, 1, w.o, k::linear_gr_write(x_inout, ws.inj), s);
    gr_read(m.mlp_gr, x_inout, 1, s);
    moe(m.moe, -1, x_inout, io, s);
}

void Forward::mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const MtpWeights& m = ctx_.weights->mtp();
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    qsa(m.attn, kMtpCache, -1, ws.X_mtp, io, s);
    gr_read(m.mlp_gr, ws.X_mtp, T, s);
    moe(m.moe, -1, ws.X_mtp, io, s);
}

void Forward::mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T = io.T;
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
    k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
    dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    // Prefill only needs MTP's KV cache and indexer state; attention/O/MLP/MoE outputs are unused.
    const QsaWeights& w = m.attn;
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s);
    k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                       st.block_keys, ws.q_idx, s);
}

void Forward::dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                         const int32_t* valid_count_dev, int32_t pos0_host,
                                         cudaStream_t s) {
    dflash_context_project(T, s);
    dflash_context_write(T, pos0_dev, valid_count_dev, pos0_host, s);
}

void Forward::dflash_context_project(int32_t T, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_project: DFlash2 is not loaded");
    }
    Workspace& ws            = *ctx_.ws;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    const int32_t T_mat      = std::min(T, ws.dflash_max_ctx_rows);
    if (T_mat <= 0) return;

    dense(ws.dflash_feat, T_mat, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), T_mat, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    const std::size_t layer_stride = std::size_t(ws.dflash_max_ctx_rows) * 2 * k::kDflashKvDim;
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        dense(ws.dflash_ctx, T_mat, df.layer(l).kv_proj,
              k::linear_store_bf16(ws.dflash_ctx_kv + std::size_t(l) * layer_stride), s);
    }
}

void Forward::dflash_context_write(int32_t T, const int32_t* pos0_dev,
                                   const int32_t* valid_count_dev, int32_t pos0_host,
                                   cudaStream_t s) {
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    const int32_t T_mat      = std::min(T, ws.dflash_max_ctx_rows);
    const int32_t pos_start  = pos0_host + (T - T_mat);
    if (T_mat <= 0) return;
    const std::size_t layer_stride = std::size_t(ws.dflash_max_ctx_rows) * 2 * k::kDflashKvDim;
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        k::dflash_context_kv_write(ws.dflash_ctx_kv + std::size_t(l) * layer_stride,
                                   df.layer(l).k_norm, pos0_dev, valid_count_dev, T_mat,
                                   pos_start, k::kDflashRingCapacity, cfg.rms_norm_eps,
                                   st.dflash_k_ring(l), st.dflash_v_ring(l), s);
    }
}

bool Forward::dflash_context_project_async(int32_t T, cudaStream_t s) {
    static const bool kOn = [] {
        const char* v = std::getenv("PICKLE_DFLASH_CTX_OVERLAP");
        return !(v && v[0] == '0');
    }();
    // Decode widths only: the A16 small-T GEMMs use no shared linear workspace.
    if (!kOn || !ctx_fork_ || T > dims::kMaxStepTokens || ctx_.dense_bf16) return false;
    check(cudaEventRecord(ctx_fork_, s), "ctx fork");
    check(cudaStreamWaitEvent(ctx_.bg_stream, ctx_fork_, 0), "ctx fork wait");
    dflash_context_project(T, ctx_.bg_stream);
    check(cudaEventRecord(ctx_join_, ctx_.bg_stream), "ctx join");
    ctx_pending_ = true;
    return true;
}

void Forward::dflash_context_join(cudaStream_t s) {
    if (!ctx_pending_) return;
    check(cudaStreamWaitEvent(s, ctx_join_, 0), "ctx join wait");
    ctx_pending_ = false;
}

void Forward::dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                 const int32_t* add_count_dev, const uint32_t* seq_dev,
                                 const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, bool use_draft_head,
                                 cudaStream_t s, float* conf_out) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    const DFlashWeights& df = *ctx_.dflash;
    constexpr int32_t S     = k::kDflashDraftSlots;

    dflash_draft_forward(anchor_dev, pos0_dev, add_count_dev, s);

    // ws.dflash_n[0..6] now holds the 7 final normalized mask hidden states.
    const bool use_short = use_draft_head && ctx_.weights->draft_head().codes != nullptr;
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    const cudaStream_t aux = fork_aux(fake_io, s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        if (ctx_.dense_bf16 && ctx_.weights->lm_head().bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, S, ctx_.weights->lm_head().bf16,
                                            ws.dflash_supp_ids, ws.dflash_supp_count,
                                            ws.dflash_supp_logits, st_s);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, S, ctx_.weights->lm_head().codes,
                                           ctx_.weights->lm_head().scales, ws.dflash_supp_ids,
                                           ws.dflash_supp_count, ws.dflash_supp_logits, st_s);
        }
    };
    if (aux) {
        dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g),
              aux);
        if (use_short) launch_supp(aux);
    }
    if (use_short) {
        draft_head(ws.dflash_n, S, ws.logits, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            launch_supp(s);
        } else {
            join_aux(s);
        }
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s, ws.dflash_supp_logits, ws.dflash_supp_ids,
                         ws.dflash_supp_count);
    } else {
        lm_head(ws.dflash_n, S, ws.logits, s);
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s);
        if (aux) {
            join_aux(s);
        } else {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
        }
    }
    k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                df.selector().predecessor_codebook,
                                df.selector().successor_codebook, anchor_dev, ws.dflash_frontier,
                                seq_dev, sampling_cfg, S, drafts_out, dists_out, s, conf_out);
}

void Forward::dflash_draft_forward(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                   const int32_t* add_count_dev, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_forward: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    constexpr int32_t B     = k::kDflashBlockSize;

    k::dflash_embed_block(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                          ws.dflash_n, pos0_dev, add_count_dev, ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                st.dflash_v_ring(l), ws.dflash_frontier, B, cfg.sliding_window,
                                k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                ws.dflash_attn_ws, s);
        dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
        dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }
}

}  // namespace qwengine::model
