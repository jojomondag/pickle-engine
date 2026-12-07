#include "model/step_graph.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct DevLayout {
    std::size_t in, out, scratch, dists, config, counts, x_ar, total;
};

DevLayout dev_layout() {
    DevLayout l{};
    std::size_t off = 0;
    l.in      = off; off = align_up(off + sizeof(StepInDev));
    l.out     = off; off = align_up(off + sizeof(StepOutDev));
    l.scratch = off; off = align_up(off + sizeof(StepScratch));
    l.dists   = off; off = align_up(off + sizeof(StepDraftDists));
    l.config  = off; off = align_up(off + sizeof(k::SamplingConfig));
    l.counts  = off; off = align_up(off + sizeof(int32_t) * dims::kVocab);
    l.x_ar    = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total   = off;
    return l;
}

constexpr int32_t kDraftPositionOffset = 2;

// PICKLE_DADAPT_DUMP=<file> (default off; offline draft-adaptation data, tools/dadapt/):
//   'DBK1' frontier anchor drafts[7] topk_ids[7][16] topk_vals[7][16] (f32) h[7][2048] (bf16):
//          the DFlash block's final normalized hidden states (the input of the head and the
//          candidate selector), written after every draft block (first_token and verify rounds).
//   'VRF2' T pos0 count k draft_kind accepted drafts[k] licensed[count] then per licensed row j:
//          support, idx[20], prob[20] (draft_kind 1 = the drafts are the DFlash block's, 0 = lookup):
//          the target's filtered (temperature/top-p) distribution of every row that emitted a
//          token, i.e. the teacher-forced p at position pos0 + 1 + j (sampled verify rounds only).
//   'FST1' position token: a request's first token (turn boundary; no p).
std::FILE* dadapt_dump() {
    static std::FILE* f = [] {
        const char* p = std::getenv("PICKLE_DADAPT_DUMP");
        return (p && *p) ? std::fopen(p, "ab") : nullptr;
    }();
    return f;
}

}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt),
      use_graphs_(use_graphs),
      mtp_(mtp),
      dflash_(dflash),
      logit_diagnostics_(logit_diagnostics) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.options().mtp) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP");
    }
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2");
    }
    const DevLayout l = dev_layout();
    dev_              = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b       = static_cast<unsigned char*>(dev_.p);
    in_dev_       = reinterpret_cast<StepInDev*>(b + l.in);
    out_dev_      = reinterpret_cast<StepOutDev*>(b + l.out);
    scratch_      = reinterpret_cast<StepScratch*>(b + l.scratch);
    dists_        = reinterpret_cast<StepDraftDists*>(b + l.dists);
    config_dev_   = reinterpret_cast<k::SamplingConfig*>(b + l.config);
    token_counts_ = reinterpret_cast<int32_t*>(b + l.counts);
    x_ar_         = reinterpret_cast<float*>(b + l.x_ar);
    host_         = MappedHostBuffer(align_up(sizeof(StepInDev)) + sizeof(StepOutDev));
    in_host_      = static_cast<StepInDev*>(host_.data());
    out_host_     = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.data()) +
                                              align_up(sizeof(StepInDev)));
    in_mapped_    = static_cast<const StepInDev*>(host_.device_ptr());
    out_mapped_   = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.device_ptr()) +
                                                align_up(sizeof(StepInDev)));
    set_sampling(k::SamplingConfig{});
}

void StepRunner::set_sampling(const k::SamplingConfig& config) {
    const bool next_raw_greedy =
        !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
        config.frequency_penalty == 0.0f;
    raw_greedy_         = next_raw_greedy;
    k::SamplingConfig c = config;
    c.token_counts      = token_counts_;
    cudaStream_t s      = rt_.stream();
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemsetAsync(token_counts_, 0, sizeof(int32_t) * dims::kVocab, s));
    CUDA_CHECK(cudaMemcpyAsync(config_dev_, &c, sizeof(c), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void StepRunner::reset_graphs() {
    for (auto& set : graphs_) {
        for (auto& g : set) g.reset();
    }
}

// Captures the decode/verify CUDA graphs at startup, for both the sampled and the raw-greedy set and for every width
// the speculation schedule can pick, so no request pays the capture stall (first token, or the first step at a new
// width or after a greedy/sampling switch). Ported from upstream qwengine 23473b2; PickleEngine's block schedule uses
// every width up to kStepMaxTokens, not only {1, 8}. A capture failure leaves the lazy path in step() in charge.
void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    cudaStream_t s              = rt_.stream();
    const bool saved_raw_greedy = raw_greedy_;
    const bool draft_en         = mtp_ || dflash_;
    const int32_t max_width     = dflash_ ? int32_t(kStepMaxTokens) : (mtp_ ? 4 : 1);
    try {
        for (const bool greedy_mode : {false, true}) {
            raw_greedy_      = greedy_mode;
            GraphSet& graphs = graphs_[greedy_mode ? 1 : 0];
            for (int32_t T = 1; T <= max_width && T <= int32_t(kStepMaxTokens); ++T) {
                if (graphs[std::size_t(T)]) continue;
                DecodeGraphDefinition def;
                def.capture(s, [&] { enqueue_step(T, s, draft_en); });
                auto g = std::make_unique<DecodeGraphExecutable>();
                g->instantiate(def);
                g->upload(s);
                graphs[std::size_t(T)] = std::move(g);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    } catch (...) {
        raw_greedy_ = saved_raw_greedy;
        reset_graphs();
        return;
    }
    raw_greedy_ = saved_raw_greedy;
}

void StepRunner::enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done) {
    Forward& fwd        = rt_.forward();
    Workspace& ws       = rt_.ws();
    const MtpWeights& m = rt_.weights().mtp();
    if (!transition_done) step_mtp_transition(in_dev_, out_dev_, T, scratch_, s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], ws.X_mtp, x_ar_, s);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_, x_ar_, s);
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_, mio1, s);
        fwd.final_mixer(m.mixer, x_ar_, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], nullptr, nullptr, s);
    }
    for (int32_t i = 0; i + 1 < kMtpDrafts; ++i) {
        StepIo aio;
        aio.T         = 1;
        aio.tokens    = &scratch_->ar_token[i];
        aio.positions = &scratch_->ar_positions[i];
        aio.pass      = Pass::Decode;
        fwd.mtp_layer(x_ar_, aio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        const bool need_hidden = (i + 2 < kMtpDrafts);
        draft_and_advance(&scratch_->ar_positions[i], i + 1, &dists_->next[i + 1],
                          need_hidden ? ws.X_mtp : nullptr, need_hidden ? x_ar_ : nullptr, s);
    }
}

void StepRunner::draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                              k::DraftDistribution* dist, cudaStream_t s) {
    Forward& fwd         = rt_.forward();
    Workspace& ws        = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head      = w.draft_head().codes != nullptr;
    const int32_t n      = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, rows, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, rows, ws.logits, s);
    }
    k::sample_drafts(ws.logits, rows, n, n, head ? w.draft_vocab() : nullptr, config_dev_, positions,
                     kDraftPositionOffset, &in_dev_->seq, out_dev_->mtp_drafts, overlay_len,
                     scratch_->mtp_token, dist, ws.sample_ws, ws.sample_ws_bytes, s);
}

void StepRunner::draft_and_advance(const int32_t* position, int32_t slot,
                                   k::DraftDistribution* dist, const float* src_hidden,
                                   float* dst_hidden, cudaStream_t s) {
    if (!raw_greedy_) {
        draft_tokens(1, position, slot, dist, s);
        step_ar_advance(src_hidden, dst_hidden, out_dev_, scratch_, slot, s);
        return;
    }
    Forward& fwd          = rt_.forward();
    Workspace& ws         = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_greedy_draft_advance(ws.logits, n, head ? w.draft_vocab() : nullptr, src_hidden,
                              dst_hidden, out_dev_, scratch_, dist, slot, s);
}

void StepRunner::enqueue_step(int32_t T, cudaStream_t s, bool draft) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T         = T;
    io.tokens    = in_dev_->tokens;
    io.positions = in_dev_->positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    fwd.embed(io, s);
    for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
    // The DFlash context projection reads only this step's taps: it overlaps the final mixer,
    // lm_head and accept on the background stream; only the ring write waits for the accept.
    const bool ctx_async = dflash_ && fwd.dflash_context_project_async(T, s);
    fwd.final_mixer(rt_.weights().mixer(), ws.X, T, ws.mix, s);
    static const bool kScreenLmHead = []() {
        const char* env = std::getenv("WEZGINE_SCREEN_LM_HEAD");
        return env == nullptr || env[0] != '0';
    }();
    static const bool kScreenLmHeadSampled = []() {
        const char* env = std::getenv("PICKLE_SCREEN_LM_HEAD_SAMPLED");
        return env == nullptr || env[0] != '0';
    }();
    const bool screen_avail = kScreenLmHead && !logit_diagnostics_ &&
                              T <= dims::kMaxStepTokens && rt_.weights().has_lm_head_q2() &&
                              rt_.weights().lm_head().codes != nullptr;
    const bool use_screened         = screen_avail && raw_greedy_;
    const bool use_screened_sampled = screen_avail && !raw_greedy_ && kScreenLmHeadSampled;
    if (!use_screened && !use_screened_sampled) {
        fwd.lm_head(ws.mix, T, ws.logits, s);
        if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_, s);
    }
    bool transition_done = false;
    if (T == 1) {
        if (use_screened) {
            const auto& q2 = rt_.weights().lm_head_q2();
            const auto& lm = rt_.weights().lm_head();
            step_screened_lm_head_greedy_decode_1(ws.mix, q2.codes, q2.scales, lm.codes, lm.scales,
                                                  dims::kVocab, in_dev_, out_dev_, scratch_,
                                                  config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, config_dev_,
                                 draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (use_screened_sampled) {
            const auto& q2 = rt_.weights().lm_head_q2();
            const auto& lm = rt_.weights().lm_head();
            step_screened_lm_head_sampled_partial(ws.mix, 1, q2.codes, q2.scales, lm.codes,
                                                  lm.scales, dims::kVocab, in_dev_, scratch_,
                                                  config_dev_, ws.sample_ws, ws.sample_ws_bytes, s);
            k::sample_from_partial_tiles(kScreenSampledTiles, 1, dims::kVocab, config_dev_,
                                         in_dev_->positions, k::kSamplePurposeDecode,
                                         out_dev_->licensed, ws.sample_ws, ws.sample_ws_bytes, s);
            step_finish_single(in_dev_, out_dev_, s);
        } else {
            k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_->positions,
                      k::kSamplePurposeDecode, out_dev_->licensed, ws.sample_ws,
                      ws.sample_ws_bytes, s);
            step_finish_single(in_dev_, out_dev_, s);
        }
    } else {
        if (use_screened) {
            const auto& q2 = rt_.weights().lm_head_q2();
            const auto& lm = rt_.weights().lm_head();
            step_screened_lm_head_greedy_verify_accept(ws.mix, T, q2.codes, q2.scales, lm.codes,
                                                       lm.scales, dims::kVocab, in_dev_, out_dev_,
                                                       scratch_, st.gdn_control(), config_dev_,
                                                       draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (use_screened_sampled) {
            const auto& q2 = rt_.weights().lm_head_q2();
            const auto& lm = rt_.weights().lm_head();
            CUDA_CHECK(cudaMemcpyAsync(&out_dev_->length, &in_dev_->length, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
            step_screened_lm_head_sampled_partial(ws.mix, T, q2.codes, q2.scales, lm.codes,
                                                  lm.scales, dims::kVocab, in_dev_, scratch_,
                                                  config_dev_, ws.accept_ws, ws.accept_ws_bytes, s);
            k::speculative_accept_from_partial_tiles(
                kScreenSampledTiles, out_dev_->target, in_dev_->drafts, &in_dev_->k, T - 1,
                dims::kVocab, config_dev_, &out_dev_->length, &out_dev_->anchor, out_dev_->licensed,
                &out_dev_->licensed_count, &out_dev_->accepted, ws.accept_ws, ws.accept_ws_bytes, s,
                dists_->next, &in_dev_->draft_kind);
            step_set_gdn_commit(out_dev_, st.gdn_control(), s);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&out_dev_->length, &in_dev_->length, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
            k::speculative_accept(out_dev_->target, ws.logits, in_dev_->drafts, &in_dev_->k, T - 1,
                                  dims::kVocab, config_dev_, &out_dev_->length, &out_dev_->anchor,
                                  out_dev_->licensed, &out_dev_->licensed_count,
                                  &out_dev_->accepted, ws.accept_ws, ws.accept_ws_bytes, s,
                                  dists_->next, &in_dev_->draft_kind);
            step_set_gdn_commit(out_dev_, st.gdn_control(), s);
        }
        // 7680 fold tiles / 128 = 60 exact tiles/CTA (no tail wave); matches the faster ~255 us
        // draft pass while leaving 42 SMs immediately available on RTX 5090.
        constexpr int32_t kBackgroundFoldCtas = 128;
        const bool overlap_fold               = draft || dflash_;
        const cudaStream_t bg                 = overlap_fold ? fwd.fork_background(s) : nullptr;
        k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, bg ? bg : s,
                    bg ? kBackgroundFoldCtas : 0);
        k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_->licensed_count, T, bg ? bg : s);
    }
    if (dflash_) {
        if (ctx_async) {
            fwd.dflash_context_join(s);
            fwd.dflash_context_write(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0, s);
        } else {
            fwd.dflash_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count,
                                           0, s);
        }
        if (draft) {
            fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->positions[0],
                                   &out_dev_->licensed_count, &in_dev_->seq, config_dev_,
                                   out_dev_->mtp_drafts, dists_->next,
                                   rt_.options().dflash_use_draft_head, s, out_dev_->mtp_conf);
        }
    } else if (draft && mtp_) {
        enqueue_mtp(T, ws.X, s, transition_done);
    }
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
}

StepResult StepRunner::finish(double seconds, bool draft) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(int32_t) * std::size_t(r.count));
    const int32_t max_d = dflash_ ? k::kDflashDraftSlots : kMtpDrafts;
    r.mtp_count         = draft ? max_d : 0;
    if (draft) {
        std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(int32_t) * std::size_t(max_d));
        if (dflash_) std::memcpy(r.mtp_conf, out_host_->mtp_conf, sizeof(float) * std::size_t(max_d));
        // PICKLE_DRAFT_DUMP=<path>: append each round's drafts and confidence bits (parity checks
        // of draft-path changes: identical files = bit-identical drafter output).
        static std::FILE* dump = [] {
            const char* p = std::getenv("PICKLE_DRAFT_DUMP");
            return (p && *p) ? std::fopen(p, "a") : nullptr;
        }();
        if (dflash_ && dadapt_dump()) {
            Workspace& ws = rt_.ws();
            constexpr int32_t S = k::kDflashDraftSlots, K = k::kDflashSelectorTopK,
                              H = k::kDflashHidden;
            std::vector<int32_t> ids(std::size_t(S * K));
            std::vector<float> vals(std::size_t(S * K));
            std::vector<uint16_t> h(std::size_t(S * H));
            int32_t hdr[3] = {0x314B4244, 0, 0};
            CUDA_CHECK(cudaMemcpy(&hdr[1], ws.dflash_frontier, 4, cudaMemcpyDeviceToHost));
            hdr[2] = out_host_->anchor;
            CUDA_CHECK(cudaMemcpy(ids.data(), ws.dflash_topk_ids, ids.size() * 4,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vals.data(), ws.dflash_topk_vals, vals.size() * 4,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h.data(), ws.dflash_n, h.size() * 2, cudaMemcpyDeviceToHost));
            std::FILE* f = dadapt_dump();
            std::fwrite(hdr, 4, 3, f);
            std::fwrite(r.mtp_drafts, 4, std::size_t(S), f);
            std::fwrite(ids.data(), 4, ids.size(), f);
            std::fwrite(vals.data(), 4, vals.size(), f);
            std::fwrite(h.data(), 2, h.size(), f);
            std::fflush(f);
        }
        if (dump) {
            for (int32_t i = 0; i < max_d; ++i) {
                std::uint32_t bits = 0;
                if (dflash_) std::memcpy(&bits, &r.mtp_conf[i], sizeof(bits));
                std::fprintf(dump, "%d:%08x ", r.mtp_drafts[i], bits);
            }
            std::fprintf(dump, "| %d\n", r.count);
            std::fflush(dump);
        }
    }
    if (logit_diagnostics_) {
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    }
    r.seconds       = seconds;
    last_mtp_count_ = r.mtp_count;
    last_mtp_.fill(0);
    if (r.mtp_count > 0) {
        std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_.begin());
    }
    return r;
}

StepResult StepRunner::first_token(int32_t length) {
    const int32_t rows = rt_.last_rows();
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    cudaStream_t s = rt_.stream();
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    const auto t0  = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position() - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd.final_mixer(rt_.weights().mixer(), x_last, 1, ws.mix, s);
    fwd.lm_head(ws.mix, 1, ws.logits, s);
    static const bool hash_logits = [] {
        const char* e = std::getenv("PICKLE_PREFILL_TIMING");
        return e != nullptr && e[0] == '2';
    }();
    if (hash_logits) {
        std::vector<uint32_t> row(std::size_t(dims::kVocab));
        CUDA_CHECK(cudaMemcpyAsync(row.data(), ws.logits, row.size() * 4, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t v : row) { h ^= v; h *= 1099511628211ULL; }
        first_logits_hash_ = h;
    }
    if (logit_diagnostics_) step_logit_gaps(ws.logits, 1, out_dev_, s);
    k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_->positions, k::kSamplePurposePrefill,
              out_dev_->licensed, ws.sample_ws, ws.sample_ws_bytes, s);
    step_finish_single(in_dev_, out_dev_, s);
    const bool draft_mtp    = mtp_ && rt_.options().max_context - rt_.position() >= kMtpDrafts - 1;
    const bool draft_dflash = dflash_ && rt_.options().max_context - rt_.position() >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_dflash) {
        rt_.sync_dflash_supplement(s);
        // PICKLE_FIRST_CONF=1: also write this block's draft confidences. Without it the first
        // verify round of a request decides its width from the previous request's last
        // confidences (state leaking between requests and sessions; sup-fast-path).
        static const bool kFirstConf = [] {
            const char* v = std::getenv("PICKLE_FIRST_CONF");
            return v != nullptr && std::atoi(v) != 0;
        }();
        fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->length, nullptr, &in_dev_->seq,
                               config_dev_, out_dev_->mtp_drafts, dists_->next,
                               rt_.options().dflash_use_draft_head, s,
                               kFirstConf ? out_dev_->mtp_conf : nullptr);
    } else if (draft_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(x_ar_, x_last, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s));
        enqueue_mtp(1, x_ar_, s, /*transition_done=*/false);
    }
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (std::FILE* f = dadapt_dump()) {
        const int32_t rec[3] = {0x31545346, rt_.position(), out_host_->licensed[0]};
        std::fwrite(rec, 4, 3, f);
        std::fflush(f);
    }
    return finish(secs, draft);
}

StepResult StepRunner::step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts) {
    const int32_t k = int32_t(drafts.size());
    const int32_t T = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    const int32_t p0 = rt_.position();
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    const bool draft = (mtp_ && rt_.options().max_context - p0 - T >= kMtpDrafts - 1) ||
                       (dflash_ && rt_.options().max_context - p0 - T >= 1);
    const bool graph = use_graphs_ && ((!mtp_ && !dflash_) || draft);
    cudaStream_t s   = rt_.stream();
    const uint32_t seq = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0] = anchor;
    for (int32_t j = 0; j < k; ++j) {
        in_host_->tokens[j + 1] = drafts[std::size_t(j)];
        in_host_->drafts[j]     = drafts[std::size_t(j)];
    }
    for (int32_t j = 0; j < T; ++j) in_host_->positions[j] = p0 + j;
    in_host_->k          = k;
    in_host_->length     = p0;
    in_host_->seq        = seq;
    in_host_->draft_kind = mtp_drafts && k > 0 && k <= last_mtp_count_ &&
                           std::equal(drafts.begin(), drafts.end(), last_mtp_.begin());

    GraphSet& graphs = graphs_[raw_greedy_ ? 1 : 0];
    if (graph && !graphs[std::size_t(T)]) {
        auto& g = graphs[std::size_t(T)];
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft); });
        g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Gather T * 2048 B of FP8 PLE rows from mmap/RAM into host-mapped pinned memory before launch.
    rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(), rt_.ple_staging_host());
    if (dflash_) {
        rt_.note_dflash_tokens(std::span<const int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(s);
    }
    if (graph) {
        graphs[std::size_t(T)]->launch(s);
    } else {
        enqueue_step(T, s, draft);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (std::FILE* f = dadapt_dump(); f && !raw_greedy_ && T >= 2) {
        // Before finish(): the record order is VRF1 (this round's p) then DBK1 (the next block).
        const k::SamplingWorkspace w =
            k::make_sampling_workspace_layout(dims::kVocab, T).bind(rt_.ws().accept_ws);
        const int32_t n = out_host_->licensed_count;
        constexpr int32_t C = k::kSamplerCandidateCap;
        std::vector<int32_t> sup(static_cast<std::size_t>(T)), idx(static_cast<std::size_t>(T * C));
        std::vector<float> prob(static_cast<std::size_t>(T * C));
        CUDA_CHECK(cudaMemcpy(sup.data(), w.dist_support, sup.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(idx.data(), w.dist_idx, idx.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(prob.data(), w.dist_prob, prob.size() * 4, cudaMemcpyDeviceToHost));
        const int32_t hdr[7] = {0x32465256, T, p0, n, k, in_host_->draft_kind,
                                out_host_->accepted};
        std::fwrite(hdr, 4, 7, f);
        std::fwrite(in_host_->drafts, 4, std::size_t(k), f);
        std::fwrite(out_host_->licensed, 4, std::size_t(n), f);
        for (int32_t j = 0; j < n; ++j) {
            std::fwrite(&sup[std::size_t(j)], 4, 1, f);
            std::fwrite(&idx[std::size_t(j * C)], 4, std::size_t(C), f);
            std::fwrite(&prob[std::size_t(j * C)], 4, std::size_t(C), f);
        }
        std::fflush(f);
    }
    StepResult r = finish(secs, draft);
    int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

}  // namespace qwengine::model
