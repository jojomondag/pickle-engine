// Layer-by-layer CUDA event micro-profiler for Qwen4-35B-A3B decode/verify steps.
// Breaks down exact GPU microseconds per stage (GR, GDN, QSA, MoE, lm_head, MTP) on RTX 5090.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/tokenizer.h"

#include <fstream>
#include <sstream>

#include <cuda_runtime.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~Timer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return double(ms) * 1000.0;
    }
};

void profile_step_breakdown(ModelRuntime& rt, int32_t T, int iters) {
    cudaStream_t s  = rt.stream();
    Workspace& ws   = rt.ws();
    ModelState& st  = rt.state();
    Forward& fwd    = rt.forward();
    const auto& wts = rt.weights();

    // Prepare T dummy tokens at current position
    std::vector<int32_t> h_toks(T, 100);
    std::vector<int32_t> h_pos(T);
    for (int32_t i = 0; i < T; ++i) h_pos[i] = rt.position() + i;
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    rt.ple_store().gather_tokens(h_toks.data(), T, rt.ngram_history(), rt.ple_staging_host());

    StepIo io;
    io.T         = T;
    io.tokens    = ws.tokens;
    io.positions = ws.positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;

    Timer timer;
    std::map<std::string, double> us;

    // Warmup 2 full passes
    for (int w = 0; w < 2; ++w) {
        fwd.embed(io, s);
        for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
        fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        fwd.lm_head(ws.mix, T, ws.logits, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto bf16 = [](const Bf16Weight& w) -> k::Bf16Weight { return {w.data, w.n, w.k}; };
    auto dense_fp8 = [&](const __nv_bfloat16* x, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, rt.options().fp8_path);
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, const Bf16Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, bf16(w), ep, fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    };

    for (int it = 0; it < iters; ++it) {
        us["01_embed"] += timer.measure_us(s, [&] { fwd.embed(io, s); });

        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const LayerWeights& L = wts.layer(l);
            if (l == dims::kPleLayer) {
                us["02_ple_L1"] += timer.measure_us(s, [&] {
                    const PleWeights& pw = wts.ple();
                    k::ple_dequant(rt.ple_staging_device(), T, rt.ple_store().weight_scale(), ws.E, s);
                    dense_fp8(ws.E, pw.key, k::linear_store_bf16(ws.K));
                    dense_fp8(ws.E, pw.value, k::linear_store_bf16(ws.V));
                    const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data, pw.conv.data};
                    k::ple_mix(ws.X, ws.K, ws.V, mw, st.ple_conv_state(), ws.c_record, T,
                               io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
                });
            }

            // Attention GR read (split into gr_norm_down vs gr_up)
            us["03a_attn_gr_down_x40"] += timer.measure_us(s, [&] {
                k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            });
            us["03b_attn_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            if (L.qsa) {
                const QsaWeights& qw = L.attn;
                const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                us["06_qsa_qkv_idx_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, qw.qkv, k::linear_store_bf16(ws.qkv));
                    dense_bf16(ws.mix, qw.idx_qk, k::linear_store_bf16(ws.idx));
                });
                us["07_qsa_rope_kv_idxprep_x10"] += timer.measure_us(s, [&] {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s);
                    k::indexer_prepare(ws.idx, io.positions, T, qw.idx_q_norm.data, qw.idx_k_norm.data,
                                       qst.ring, qst.block_keys, ws.q_idx, s);
                });
                us["08a1_idx_score_x10"] += timer.measure_us(s, [&] {
                    k::indexer_score_launch(ws.q_idx, qst.block_keys, io.positions, T, st.max_blocks(),
                                            ws.score_ws, ws.score_ws_bytes, s);
                });
                us["08a2_idx_select_x10"] += timer.measure_us(s, [&] {
                    k::indexer_select_launch(ws.score_ws, st.max_blocks(), io.positions, T, ws.selected,
                                             ws.counts, s);
                });
                us["08a3_ram_gather_x10"] += timer.measure_us(s, [&] {
                    if (qst.kv.tier.table != nullptr) {
                        k::qsa_ram_gather(qst.kv, ws.selected, ws.counts, io.positions, T, s);
                    }
                });
                us["08b_qsa_attn_x10"] += timer.measure_us(s, [&] {
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                });
                us["09_qsa_oproj_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.attn, qw.o, k::linear_gr_write(ws.X, ws.inj));
                });
            } else {
                const GdnWeights& gw = L.gdn;
                const int32_t gi = dims::gdn_index(l);
                us["04a_gdn_qkvz_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, gw.qkvz, k::linear_store_bf16(ws.qkvz));
                });
                us["04b_gdn_ab_x30"] += timer.measure_us(s, [&] {
                    dense_bf16(ws.mix, gw.ab, k::linear_store_f32(ws.ab));
                });
                us["05_gdn_conv_rec_norm_x30"] += timer.measure_us(s, [&] {
                    if (T == 1) {
                        k::gdn_conv_decode(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), ws.core, s);
                    } else {
                        k::gdn_conv_record(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.core, s);
                    }
                    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, gw.norm.data, ws.normed, T, s);
                });
                us["05b_gdn_outproj_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.normed, gw.out, k::linear_gr_write(ws.X, ws.inj));
                });
            }

            // MLP GR read (split into gr_norm_down vs gr_up)
            us["10a_mlp_gr_down_x40"] += timer.measure_us(s, [&] {
                k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            });
            us["10b_mlp_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            // MoE breakdown
            us["11a_router_gemv_x40"] += timer.measure_us(s, [&] {
                dense_bf16(ws.mix, L.moe.router, k::linear_store_f32(ws.router));
            });
            us["11b_moe_route_x40"] += timer.measure_us(s, [&] {
                k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts, s);
            });
            us["12_moe_shared_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.mix, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dense_fp8(ws.shared_h, L.moe.shared_down,
                          k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
            });
            us["13_moe_up_x40"] += timer.measure_us(s, [&] {
                k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act, false, s);
            });
            us["14_moe_down_x40"] += timer.measure_us(s, [&] {
                k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                           L.experts, ws.y_shared, ws.inj, ws.X,
                                           ws.moe_decode.ypart, ws.moe_decode.done, false, s);
            });
        }

        us["15_final_mixer"] += timer.measure_us(s, [&] {
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        });
        us["16_lm_head"] += timer.measure_us(s, [&] {
            fwd.lm_head(ws.mix, T, ws.logits, s);
        });
        if (wts.draft_head().codes) {
            us["17_draft_head_x3"] += timer.measure_us(s, [&] {
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
            });
        } else if (rt.options().mtp) {
            us["17_mtp_lm_head_x3"] += timer.measure_us(s, [&] {
                fwd.lm_head(ws.mix, T, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
            });
        }
        if (rt.has_dflash()) {
            const auto& df  = rt.dflash_weights();
            const auto& cfg = df.config();
            constexpr int32_t B = k::kDflashBlockSize;
            constexpr int32_t S = k::kDflashDraftSlots;
            us["19_df_ctx_mat"] += timer.measure_us(s, [&] {
                fwd.dflash_context_materialize(T, nullptr, nullptr, rt.position(), s);
            });
            // Measure individual DFlash2 block stages
            int32_t h_anc = 100, h_fr = rt.position() + T;
            CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anc, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ws.positions, &h_fr, 4, cudaMemcpyHostToDevice));
            us["20_df_embed"] += timer.measure_us(s, [&] {
                k::dflash_embed_block(wts.embedding().device, ws.tokens, cfg.mask_token_id,
                                      df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                                      ws.dflash_n, ws.positions, nullptr, ws.dflash_frontier, s);
            });
            for (int32_t l = 0; l < k::kDflashLayers; ++l) {
                const auto& L = df.layer(l);
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_n, B, fp8(L.attention_conv.kernel_projection),
                                  k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj,
                                           L.attention_conv.base_kernel, B, ws.dflash_conv_in, s);
                });
                us["22_df_qkv_rope_x5"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_conv_in, B, fp8(L.qkv_proj),
                                  k::linear_store_bf16(ws.dflash_qkv), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                                           cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                           s);
                });
                us["23_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                    k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                            st.dflash_k_ring(l), st.dflash_v_ring(l),
                                            ws.dflash_frontier, B, cfg.sliding_window,
                                            k::kDflashRingCapacity, cfg.is_causal,
                                            ws.dflash_attn_out, ws.dflash_attn_ws, s);
                });
                us["24_df_oproj_fin_x5"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_attn_out, B, fp8(L.o_proj),
                                  k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                      L.attention_conv.base_kernel, ws.dflash_x,
                                                      L.post_attention_layernorm, B, 0,
                                                      cfg.rms_norm_eps, ws.dflash_n, s);
                });
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_n, B, fp8(L.mlp_conv.kernel_projection),
                                  k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel,
                                           B, ws.dflash_conv_in, s);
                });
                us["25_df_mlp_x5"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_conv_in, B, fp8(L.gate_up_proj),
                                  k::linear_swiglu(ws.dflash_mlp_h), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::linear_fp8(ws.dflash_mlp_h, B, fp8(L.down_proj),
                                  k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    const bool last = (l + 1 == k::kDflashLayers);
                    k::dflash_conv_finish_add_rmsnorm(
                        ws.dflash_sub_out, ws.dflash_conv_proj, L.mlp_conv.base_kernel, ws.dflash_x,
                        last ? df.norm() : df.layer(l + 1).input_layernorm, B, last ? 1 : 0,
                        cfg.rms_norm_eps, ws.dflash_n, s);
                });
            }
            const bool use_short = rt.options().dflash_use_draft_head && wts.draft_head().codes;
            const int32_t vocab  = use_short ? wts.draft_head().n : dims::kVocab;
            us["26_df_head_x7"] += timer.measure_us(s, [&] {
                if (use_short) fwd.draft_head(ws.dflash_n, S, ws.logits, s);
                else fwd.lm_head(ws.dflash_n, S, ws.logits, s);
            });
            us["27_df_topk16_sel"] += timer.measure_us(s, [&] {
                k::dflash_topk16(ws.logits, S, vocab, use_short ? wts.draft_vocab() : nullptr,
                                 ws.dflash_topk_ws, ws.dflash_topk_vals, ws.dflash_topk_ids, s);
                k::linear_bf16(ws.dflash_n, S, bf16(df.selector().hidden_projection),
                               k::linear_store_f32(ws.dflash_g), fwd.context().cublas, ws.linear_ws,
                               ws.linear_ws_bytes, s);
            });
        }
        if (rt.options().mtp) {
            us["18_mtp_layer_x3"] += timer.measure_us(s, [&] {
                StepIo mio = io;
                fwd.mtp_layer(ws.X, mio, s);
                StepIo aio = io;
                aio.T = 1;
                aio.pass = Pass::Decode;
                fwd.mtp_layer(ws.X, aio, s);
                fwd.mtp_layer(ws.X, aio, s);
            });
        }
    }

    double total = 0.0;
    for (auto& [name, val] : us) {
        val /= double(iters);
        total += val;
    }
    std::cout << "\n=== Serialized Stage Breakdown (T=" << T << ", pos=" << rt.position()
              << ", avg over " << iters << " iters) ===\n";
    for (const auto& [name, val] : us) {
        std::cout << "  " << std::left << std::setw(28) << name
                  << std::right << std::fixed << std::setprecision(1) << std::setw(8) << val << " us"
                  << " (" << std::setw(5) << (100.0 * val / total) << "%)\n";
    }
    std::cout << "  " << std::left << std::setw(28) << "SUM (serialized)"
              << std::right << std::setw(8) << total << " us ("
              << std::setprecision(1) << (1e6 / total) << " steps/s)\n";
}

// Graphed DFlash2 draft-forward micro-benchmark (B=8 rows): the whole forward as one CUDA graph,
// then each stage replayed alone (5 or 10 calls per graph) so per-kernel times exclude the
// host launch gaps of the serialized breakdown. Prints an FNV-1a hash of the forward's outputs
// (dflash_n, dflash_x) for bit-exactness checks across builds.
void profile_draft_graph(ModelRuntime& rt, int iters) {
    if (!rt.has_dflash()) return;
    cudaStream_t s  = rt.stream();
    Workspace& ws   = rt.ws();
    ModelState& st  = rt.state();
    Forward& fwd    = rt.forward();
    const auto& wts = rt.weights();
    const auto& df  = rt.dflash_weights();
    const auto& cfg = df.config();
    constexpr int32_t B = k::kDflashBlockSize;
    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto dense = [&](const __nv_bfloat16* x, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_fp8(x, B, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, rt.options().fp8_path);
    };

    int32_t h_anc = 1000, h_fr = rt.position();
    CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anc, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, &h_fr, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto graph_us = [&](auto&& fn) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(s, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 20; ++i) CUDA_CHECK(cudaGraphLaunch(ge, s));
        Timer t;
        const double us = t.measure_us(s, [&] {
            for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ge, s));
        });
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        return us / double(iters);
    };
    auto hash = [&](const void* p, std::size_t bytes) {
        std::vector<unsigned char> h(bytes);
        CUDA_CHECK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
        std::uint64_t x = 1469598103934665603ull;
        for (unsigned char c : h) { x ^= c; x *= 1099511628211ull; }
        return x;
    };

    // Bit-exactness probe: one eager forward from the fixed prefill state.
    fwd.dflash_draft_forward(ws.tokens, ws.positions, nullptr, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const std::size_t hb = sizeof(__nv_bfloat16) * B * k::kDflashHidden;
    std::cout << "draft-forward-hash: n=" << std::hex << hash(ws.dflash_n, hb)
              << " x=" << hash(ws.dflash_x, hb) << std::dec << '\n';

    std::map<std::string, double> us;
    us["0_full_forward"] = graph_us([&] { fwd.dflash_draft_forward(ws.tokens, ws.positions, nullptr, s); });
    us["0b_ctx_materialize_T8"] = graph_us([&] {
        fwd.dflash_context_materialize(8, nullptr, nullptr, rt.position() - 8, s);
    });
    us["1_embed"] = graph_us([&] {
        k::dflash_embed_block(wts.embedding().device, ws.tokens, cfg.mask_token_id,
                              df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                              ws.dflash_n, ws.positions, nullptr, ws.dflash_frontier, s);
    });
    us["2_conv_proj_gemm_x10"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l) {
            dense(ws.dflash_n, df.layer(l).attention_conv.kernel_projection, k::linear_store_bf16(ws.dflash_conv_proj));
            dense(ws.dflash_n, df.layer(l).mlp_conv.kernel_projection, k::linear_store_bf16(ws.dflash_conv_proj));
        }
    });
    us["3_conv_prepare_x10"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l) {
            k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, df.layer(l).attention_conv.base_kernel, B, ws.dflash_conv_in, s);
            k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, df.layer(l).mlp_conv.base_kernel, B, ws.dflash_conv_in, s);
        }
    });
    us["4_qkv_gemm_x5"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l)
            dense(ws.dflash_conv_in, df.layer(l).qkv_proj, k::linear_store_bf16(ws.dflash_qkv));
    });
    us["5_qk_norm_rope_x5"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l)
            k::dflash_qk_norm_rope(ws.dflash_qkv, df.layer(l).q_norm, df.layer(l).k_norm, ws.dflash_frontier, B,
                                   cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
    });
    us["6_swa_attn_x5"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l)
            k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                    st.dflash_v_ring(l), ws.dflash_frontier, B, cfg.sliding_window,
                                    k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                    ws.dflash_attn_ws, s);
    });
    us["7_oproj_gemm_x5"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l)
            dense(ws.dflash_attn_out, df.layer(l).o_proj, k::linear_store_bf16(ws.dflash_sub_out));
    });
    // conv_finish updates the residual in place; timing only (the hash above was taken first).
    us["8_conv_finish_x10"] = graph_us([&] {
        for (int32_t l = 0; l < 2 * k::kDflashLayers; ++l)
            k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                              df.layer(l / 2).mlp_conv.base_kernel, ws.dflash_x,
                                              df.layer(l / 2).post_attention_layernorm, B, 0,
                                              cfg.rms_norm_eps, ws.dflash_n, s);
    });
    us["9_gate_up_gemm_x5"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l)
            dense(ws.dflash_conv_in, df.layer(l).gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h));
    });
    us["a_down_gemm_x5"] = graph_us([&] {
        for (int32_t l = 0; l < k::kDflashLayers; ++l)
            dense(ws.dflash_mlp_h, df.layer(l).down_proj, k::linear_store_bf16(ws.dflash_sub_out));
    });
    double parts = 0.0;
    for (auto& [name, v] : us) if (name[0] != '0') parts += v;
    std::cout << "\n=== Graphed DFlash2 draft forward (B=8, pos=" << rt.position() << ", " << iters
              << " replays) ===\n";
    for (const auto& [name, v] : us)
        std::cout << "  " << std::left << std::setw(28) << name << std::right << std::fixed
                  << std::setprecision(1) << std::setw(8) << v << " us\n";
    std::cout << "  " << std::left << std::setw(28) << "SUM of stage graphs" << std::right
              << std::setw(8) << parts << " us\n";
}

// ---------------------------------------------------------------------------------------------
// tools/pickle-gate engine side: teacher-forced next-token distributions on a fixed text set.
// SPEC lines: `score <name> <text_file> <n>` (paths relative to SPEC): tokenize the file, prefill
// all but the last n+1 tokens without logits, then the last n+1 with per-row logits; row t is the
// distribution for token t+1. Every row is written as a fixed-size record (kGateK top logits by
// value, the log-sum-exp of the full row, the logit of the real next token, and -- with
// --gate-ref -- the logits at the reference row's top-k ids, so KL(ref || cand) is exact over the
// reference's top-k). `decode <name> <file> <n>`: the same rows from the DECODE path instead --
// prefill all but the last n+1 tokens, first_token, then n single-token steps (StepRunner::step,
// CUDA graphs, T = 1) whose anchors are the real tokens; the full LM head runs (the runner is
// built with logit diagnostics, which only turns off the screened greedy LM head, and without
// MTP drafting, which would overwrite the logits buffer). Off unless
// --gate is given; the engine itself is untouched.
constexpr int32_t kGateK = 32;
struct GateRow {
    int32_t item, pos, target;
    float lse, tgt;
    int32_t ids[kGateK];
    float vals[kGateK];
    float gath[kGateK];
};
static_assert(sizeof(GateRow) == 4 * (5 + 3 * kGateK));

int run_gate_dump(ModelRuntime& rt, const RuntimeOptions& opt, const std::string& spec,
                  const std::string& out_path, const std::string& ref_path) {
    if (out_path.empty()) throw std::invalid_argument("--gate needs --gate-out");
    auto read = [](const std::filesystem::path& f) {
        std::ifstream in(f, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + f.string());
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::filesystem::path tdir = std::filesystem::path(opt.model_dir) / "tokenizer-compat";
    std::string gc;
    try { gc = read(tdir / "generation_config.json"); } catch (...) {
        gc = read(std::filesystem::path(opt.model_dir) / "generation_config.json");
    }
    const text::Tokenizer tok(text::TokenizerResources{read(tdir / "tokenizer.json"),
                                                       read(tdir / "tokenizer_config.json"), gc});
    std::vector<GateRow> ref;
    if (!ref_path.empty()) {
        const std::string b = read(ref_path);
        ref.resize(b.size() / sizeof(GateRow));
        std::memcpy(ref.data(), b.data(), ref.size() * sizeof(GateRow));
    }
    const std::filesystem::path base = std::filesystem::path(spec).parent_path();
    std::istringstream lines(read(spec));
    std::ofstream out(out_path, std::ios::binary);
    std::vector<float> host(std::size_t(opt.logit_rows) * dims::kVocab);
    std::vector<int32_t> idx(dims::kVocab);
    std::size_t nrow = 0;
    int32_t item = 0;
    std::unique_ptr<StepRunner> diag;  // decode lines: the T = 1 step path with full logits
    std::string line;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::getline(lines, line)) {
        std::istringstream ls(line);
        std::string kind, name, file;
        int64_t n = 0;
        if (!(ls >> kind >> name >> file >> n) || kind[0] == '#') continue;
        if (kind != "score" && kind != "decode") throw std::invalid_argument("gate spec: unknown line " + line);
        const std::vector<int> ids = tok.encode(read(base / file));
        const int64_t L = int64_t(ids.size());
        n = std::min<int64_t>(n, kind == "decode" ? L - 2 : L - 1);  // decode needs a prefilled prefix
        const int64_t start = L - 1 - n;  // rows for positions [start, L-1)
        rt.reset_sequence();
        if (start > 0) rt.prefill(std::span<const int32_t>(ids.data(), std::size_t(start)));
        auto emit = [&](int32_t pos0, int32_t rows, const float* logits) {
            CUDA_CHECK(cudaMemcpy(host.data(), logits, std::size_t(rows) * dims::kVocab * 4,
                                  cudaMemcpyDeviceToHost));
            for (int32_t r = 0; r < rows; ++r) {
                const int32_t pos = pos0 + r;
                if (pos >= L - 1) continue;  // the last token has no target
                const float* x = host.data() + std::size_t(r) * dims::kVocab;
                GateRow g{};
                g.item = item;
                g.pos = pos;
                g.target = ids[std::size_t(pos) + 1];
                float mx = x[0];
                for (int32_t v = 1; v < dims::kVocab; ++v) mx = std::max(mx, x[v]);
                double s = 0;
                for (int32_t v = 0; v < dims::kVocab; ++v) s += std::exp(double(x[v]) - mx);
                g.lse = float(double(mx) + std::log(s));
                g.tgt = x[g.target];
                std::iota(idx.begin(), idx.end(), 0);
                auto better = [x](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); };
                std::partial_sort(idx.begin(), idx.begin() + kGateK, idx.end(), better);
                for (int32_t k = 0; k < kGateK; ++k) {
                    g.ids[k] = idx[std::size_t(k)];
                    g.vals[k] = x[g.ids[k]];
                }
                if (!ref.empty()) {
                    if (nrow >= ref.size() || ref[nrow].item != g.item || ref[nrow].pos != g.pos ||
                        ref[nrow].target != g.target)
                        throw std::runtime_error("gate: row " + std::to_string(nrow) +
                                                 " does not match the reference (text set changed?)");
                    for (int32_t k = 0; k < kGateK; ++k) g.gath[k] = x[ref[nrow].ids[k]];
                } else {
                    std::copy(std::begin(g.vals), std::end(g.vals), std::begin(g.gath));
                }
                out.write(reinterpret_cast<const char*>(&g), sizeof g);
                ++nrow;
            }
        };
        if (kind == "decode") {
            // mtp = false: the MTP draft head writes its logits into the same buffer after the
            // target's LM head, so with MTP on ws().logits would hold the draft distribution.
            if (!diag) diag = std::make_unique<StepRunner>(rt, /*use_graphs=*/true, /*mtp=*/false,
                                                           /*logit_diagnostics=*/true, false);
            const int32_t s0 = int32_t(start);  // ids[0, s0) are prefilled above
            (void)diag->first_token(rt.position());
            for (int32_t p = s0; p < int32_t(L) - 1; ++p) {
                (void)diag->step(ids[std::size_t(p)], {});
                emit(p, 1, rt.ws().logits);
            }
            std::cout << "gate item " << item << ' ' << name << " (decode) tokens " << L << " rows "
                      << (L - 1 - start) << '\n' << std::flush;
            ++item;
            continue;
        }
        PrefillHooks hooks;
        hooks.on_logits = emit;
        rt.prefill(std::span<const int32_t>(ids.data() + start, std::size_t(L - start)), &hooks);
        std::cout << "gate item " << item << ' ' << name << " tokens " << L << " rows " << (L - 1 - start)
                  << '\n' << std::flush;
        ++item;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "gate rows " << nrow << " seconds " << sec << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("profile", std::move(sink)));

        RuntimeOptions opt;
        opt.model_dir = "/mnt/data/qwen4/nvfp4";
        opt.max_context = 16384;
        opt.prefill_chunk = 2048;
        int32_t ctx_pos = 256;
        int iters = 10;
        int dump_tokens = 0;
        bool draft_graph = false;
        bool rounds_only = false;
        std::vector<int32_t> delta_sweep;  // --delta-sweep 8,16,...: small-delta TTFT at depth
        std::string text_file, logit_dump;  // --text F --logit-dump OUT: exactness dump of deltas
        std::string gate_spec, gate_out, gate_ref;  // --gate SPEC --gate-out OUT [--gate-ref REF]
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) opt.model_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) opt.dflash_dir = argv[++i];
            else if (a == "--dflash-draft-head") opt.dflash_use_draft_head = true;
            else if (a == "--dflash-full-head") opt.dflash_use_draft_head = false;
            else if (a == "--pos" && i + 1 < argc) ctx_pos = std::stoi(argv[++i]);
            else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) opt.max_context = std::uint32_t(std::stoul(argv[++i]));
            else if (a == "--prefill-chunk" && i + 1 < argc) opt.prefill_chunk = std::uint32_t(std::stoul(argv[++i]));
            else if (a == "--kv4") opt.kv = kernels::QsaKvFormat::K8V4;
            else if (a == "--tokens" && i + 1 < argc) dump_tokens = std::stoi(argv[++i]);
            else if (a == "--no-mtp") opt.mtp = false;
            else if (a == "--draft-graph") draft_graph = true;
            else if (a == "--rounds-only") rounds_only = true;
            else if (a == "--text" && i + 1 < argc) text_file = argv[++i];
            else if (a == "--logit-dump" && i + 1 < argc) logit_dump = argv[++i];
            else if (a == "--gate" && i + 1 < argc) gate_spec = argv[++i];
            else if (a == "--gate-out" && i + 1 < argc) gate_out = argv[++i];
            else if (a == "--gate-ref" && i + 1 < argc) gate_ref = argv[++i];
            else if (a == "--delta-sweep" && i + 1 < argc) {
                std::string_view list = argv[++i];
                while (!list.empty()) {
                    const std::size_t comma = list.find(',');
                    delta_sweep.push_back(std::stoi(std::string(list.substr(0, comma))));
                    list = comma == std::string_view::npos ? "" : list.substr(comma + 1);
                }
            }
            else if (a == "--widths" && i + 1 < argc) ++i;  // width list; parsed by the breakdown loop below
            else throw std::invalid_argument("unknown arg: " + std::string(a));
        }

        ModelRuntime rt(opt);
        if (!gate_spec.empty()) return run_gate_dump(rt, opt, gate_spec, gate_out, gate_ref);
        StepRunner runner(rt, /*use_graphs=*/true, rt.options().mtp, false, rt.has_dflash());

        if (!logit_dump.empty()) {
            // Exactness dump: real text tokens (--text), `ctx_pos` of them as the cached context
            // (prefilled in prefill_chunk slices), then one delta chunk per --delta-sweep size
            // with every row's FP32 logits written to --logit-dump, then the state bytes hash and
            // 64 greedy tokens (first_token + T=1 steps). Two runs (switch off/on) compare with
            // bench/logit_compare.py.
            auto read = [](const std::filesystem::path& f) {
                std::ifstream in(f, std::ios::binary);
                std::stringstream ss;
                ss << in.rdbuf();
                return ss.str();
            };
            const std::filesystem::path tdir = std::filesystem::path(opt.model_dir) / "tokenizer-compat";
            const std::string tj = read(tdir / "tokenizer.json"), tc = read(tdir / "tokenizer_config.json");
            std::string gc = read(tdir / "generation_config.json");
            if (gc.empty()) gc = read(std::filesystem::path(opt.model_dir) / "generation_config.json");
            const text::Tokenizer tok(text::TokenizerResources{tj, tc, gc});
            const std::vector<int> ids = tok.encode(read(text_file));
            int64_t need = ctx_pos;
            for (int32_t T : delta_sweep) need += T;
            if (int64_t(ids.size()) < need + 1) throw std::invalid_argument("--text too short");
            rt.reset_sequence();
            rt.prefill(std::span<const int32_t>(ids.data(), std::size_t(ctx_pos)));
            std::ofstream out(logit_dump, std::ios::binary);
            std::vector<float> row(std::size_t(dims::kVocab));
            std::size_t off = std::size_t(ctx_pos);
            int64_t rows_written = 0;
            PrefillHooks hooks;
            hooks.on_logits = [&](int32_t, int32_t rows, const float* logits) {
                for (int32_t r = 0; r < rows; ++r) {
                    CUDA_CHECK(cudaMemcpy(row.data(), logits + std::size_t(r) * dims::kVocab,
                                          row.size() * 4, cudaMemcpyDeviceToHost));
                    out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * 4));
                    ++rows_written;
                }
            };
            for (int32_t T : delta_sweep) {
                rt.prefill(std::span<const int32_t>(ids.data() + off, std::size_t(T)), &hooks);
                off += std::size_t(T);
            }
            std::vector<unsigned char> snap(rt.snapshot_bytes());
            rt.snapshot_to(snap.data());
            uint64_t h = 1469598103934665603ULL;
            for (unsigned char c : snap) { h ^= c; h *= 1099511628211ULL; }
            auto f = runner.first_token(rt.position());
            int32_t a = f.licensed[0];
            std::cout << "logit-dump rows " << rows_written << " state_hash " << std::hex << h
                      << std::dec << " state_bytes " << snap.size() << "\ngreedy " << a;
            for (int i = 1; i < 64; ++i) {
                auto r = runner.step(a, {}, false);
                a = r.licensed[r.count - 1];
                std::cout << ' ' << a;
            }
            std::cout << '\n';
            std::ofstream(logit_dump + ".state", std::ios::binary)
                .write(reinterpret_cast<const char*>(snap.data()), std::streamsize(snap.size()));
            return 0;
        }

        // Prefill `ctx_pos` tokens
        std::vector<int32_t> prompt(std::size_t(ctx_pos), 100);
        rt.reset_sequence();
        rt.prefill(prompt);
        if (draft_graph) {
            profile_draft_graph(rt, std::max(iters, 200));
            return 0;
        }
        if (!delta_sweep.empty()) {
            // Small-delta TTFT at depth: (a) exact eager prefill of T fresh tokens + first_token,
            // (b) ceil(T/8) verify-width steps over the same count of tokens (timing only: the
            // step accepts what greedy accepts; its cost does not depend on acceptance).
            auto first = runner.first_token(ctx_pos);
            (void)first;
            for (int i = 0; i < 20; ++i) runner.step(100 + i, {}, false);  // graphs + clocks
            const int reps = std::max(iters, 3);
            uint32_t salt = 1;
            auto toks = [&](int32_t T) {
                std::vector<int32_t> v(static_cast<std::size_t>(T));
                for (int32_t i = 0; i < T; ++i)
                    v[std::size_t(i)] = 1000 + int32_t((uint32_t(i) * 7919u + salt * 104729u) % 90000u);
                ++salt;
                return v;
            };
            using C = std::chrono::steady_clock;
            std::cout << "delta-sweep pos " << rt.position() << " reps " << reps << "\n";
            for (int32_t T : delta_sweep) {
                std::vector<double> pre, win;
                for (int r = 0; r < reps; ++r) {
                    auto v  = toks(T);
                    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
                    auto t0 = C::now();
                    rt.prefill(v);
                    auto f  = runner.first_token(rt.position());
                    auto t1 = C::now();
                    pre.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    (void)f;
                    auto w  = toks(T);
                    t0      = C::now();
                    for (int32_t o = 0; o < T; o += 8) {
                        const int32_t n = std::min<int32_t>(8, T - o);
                        std::vector<int32_t> d(w.begin() + o + 1, w.begin() + o + n);
                        runner.step(w[std::size_t(o)], d, false);
                    }
                    t1 = C::now();
                    win.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                std::sort(pre.begin(), pre.end());
                std::sort(win.begin(), win.end());
                std::cout << std::fixed << std::setprecision(2) << "delta T=" << T
                          << " prefill+first median " << pre[pre.size() / 2] << " ms (min "
                          << pre.front() << ")  windows x" << (T + 7) / 8 << " median "
                          << win[win.size() / 2] << " ms (min " << win.front() << ")\n";
            }
            return 0;
        }

        // 1. Measure actual CUDA-graphed T=1 and T=4 wall-clock step time
        auto r0 = runner.first_token(ctx_pos);
        int32_t anchor = r0.licensed[0];
        // Logit fingerprint: a bit-level comparison value for the model output (deterministic).
        auto fingerprint = [&] {
            std::vector<float> h(dims::kVocab);
            CUDA_CHECK(cudaMemcpy(h.data(), rt.ws().logits, sizeof(float) * dims::kVocab,
                                  cudaMemcpyDeviceToHost));
            double sum = 0.0;
            int argmax = 0;
            float mx   = h[0];
            for (std::size_t i = 0; i < h.size(); ++i) {
                sum += double(h[i]);
                if (h[i] > mx) { mx = h[i]; argmax = static_cast<int>(i); }
            }
            std::cout << "logit-fingerprint: sum=" << std::scientific << std::setprecision(10) << sum
                      << " argmax=" << argmax << " max=" << std::fixed << std::setprecision(4) << mx
                      << '\n';
        };
        fingerprint();
        if (dump_tokens > 0) {
            // Bit-exactness probe: the same deterministic greedy token trace under two builds.
            std::cout << "tokens:" << ' ' << r0.licensed[0];
            int32_t a = r0.licensed[0];
            for (int i = 1; i < dump_tokens; ++i) {
                const std::vector<int32_t> no_drafts;
                auto r = runner.step(a, no_drafts, false);
                a = r.licensed[r.count - 1];
                std::cout << ' ' << a;
            }
            std::cout << '\n';
            fingerprint();
        }
        // Warmup graphs so GPU settles at steady-state P0 clocks
        for (int i = 0; i < 30; ++i) {
            auto r = runner.step(anchor, {}, false);
            anchor = r.licensed[r.count - 1];
        }
        double sum_t1 = 0.0;
        for (int i = 0; i < 40; ++i) {
            auto r = runner.step(anchor, {}, false);
            sum_t1 += r.seconds;
            anchor = r.licensed[r.count - 1];
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "CUDA-graph T=1 decode: " << (sum_t1 / 40.0 * 1e6) << " us/step ("
                  << (40.0 / sum_t1) << " tok/s)\n";

        if (rt.options().mtp || rt.has_dflash()) {
            const char* tag = rt.has_dflash() ? "DFlash2" : "MTP";
            auto measure_width = [&](int drafts) {
                std::vector<int32_t> d(std::size_t(drafts), 100);
                // PICKLE_PROF_TOKENS=varied: distinct ordinary token ids per draft row and step
                // (all-100 rows route every row to the same 8 experts and understate a real
                // verify step's expert reads).
                static const bool varied = [] {
                    const char* tv = std::getenv("PICKLE_PROF_TOKENS");
                    return tv && std::string_view(tv) == "varied";
                }();
                auto vary = [&](int step) {
                    if (!varied) return;
                    for (int j = 0; j < drafts; ++j)
                        d[std::size_t(j)] = 1000 + (j * 7919 + step * 104729 + rt.position() * 31) % 90000;
                };
                for (int i = 0; i < 8; ++i) {
                    vary(i);
                    auto r = runner.step(anchor, d, false);
                    anchor = r.licensed[r.count - 1];
                }
                double sum = 0.0;
                const int n = rounds_only ? 400 : 40;
                for (int i = 0; i < n; ++i) {
                    vary(100 + i);
                    auto r = runner.step(anchor, d, false);
                    sum += r.seconds;
                    anchor = r.licensed[r.count - 1];
                }
                std::cout << "CUDA-graph T=" << (drafts + 1) << " verify+" << tag << ": "
                          << (sum / n * 1e6) << " us/step (" << (n / sum) << " steps/s)\n";
            };
            measure_width(1);
            measure_width(2);
            measure_width(3);
            measure_width(4);
            if (rt.has_dflash()) {
                measure_width(5);
                measure_width(6);
                measure_width(7);
            }
        }
        if (rounds_only) return 0;

        // 2. Stage-by-stage breakdown. Default: the cliff widths (4, 5) plus the full width, so a
        //    per-stage T=4 vs T=5 diff localizes any kernel that switches code paths at T=5.
        std::vector<int32_t> widths;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--widths" && i + 1 < argc) {
                std::string_view list = argv[++i];
                while (!list.empty()) {
                    const std::size_t comma = list.find(',');
                    widths.push_back(std::stoi(std::string(list.substr(0, comma))));
                    list = comma == std::string_view::npos ? "" : std::string(list.substr(comma + 1));
                }
            }
        }
        if (widths.empty()) {
            if (rt.has_dflash()) widths = {4, 5, 8};
            else widths = {1, 4};
        }
        for (int32_t tb : widths) {
            rt.reset_sequence();
            rt.prefill(prompt);
            profile_step_breakdown(rt, tb, iters);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
