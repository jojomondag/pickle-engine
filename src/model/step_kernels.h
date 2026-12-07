#pragma once

// Small device-side glue for decode/verify steps: round transition after acceptance, selection of
// the accepted column's MTP state, and single-token step bookkeeping.
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::model {

inline constexpr int32_t kStepMaxTokens = dims::kMaxStepTokens;
inline constexpr int32_t kMtpDrafts = 3;
inline constexpr int32_t kScreenCtas = 170;
inline constexpr int32_t kScreenCands = kScreenCtas * 2;
inline constexpr int32_t kScreenSampledCands = kScreenCtas * 4;
inline constexpr int32_t kScreenSampledTiles = (kScreenSampledCands + kStepMaxTokens + 15) / 16;

// Device-resident step inputs, refreshed from device-mapped host memory at the start of every graph.
struct alignas(16) StepInDev {
  int32_t tokens[kStepMaxTokens];     // [anchor, d1..dk]
  int32_t positions[kStepMaxTokens];  // base + j
  int32_t drafts[kStepMaxTokens];     // d1..dk (tokens[1..k])
  int32_t k;                          // drafts in this step (T = k + 1)
  int32_t length;                     // committed length (RNG position base)
  uint32_t seq;                       // exchange sequence number
  int32_t draft_kind;                 // 1: drafts are the previous step's MTP drafts d1..dk
  int32_t rope_delta;                 // 3D mRoPE delta for decode after vision (0 for text-only)
  int32_t pad_[3];                    // keep sizeof(StepInDev) a multiple of 16
};

// Device-resident step outputs, stored to device-mapped host memory at the end of every graph.
struct alignas(16) StepOutDev {
  int32_t licensed[kStepMaxTokens];  // accepted drafts then the correction/bonus token
  int32_t licensed_count;            // accepted + 1
  int32_t accepted;
  int32_t anchor;                    // last licensed token (next step's anchor)
  int32_t length;
  int32_t mtp_drafts[kStepMaxTokens];  // next model drafts (3 for MTP, 7 for DFlash2)
  float mtp_conf[kStepMaxTokens];      // per-slot draft top-1 softmax confidence
  int32_t target[kStepMaxTokens];    // per-column argmax of the verify logits (diagnostics)
  float target_gap[kStepMaxTokens];  // optional diagnostics: top-1 minus top-2 before MTP
  float draft_conf[kStepMaxTokens];  // DFlash2: selected-token prob per draft slot (0 = none)
  int32_t probe_id[kStepMaxTokens][2];  // PICKLE_GREEDY_PROBE: full-head top-2 ids per row
  float probe_v[kStepMaxTokens][2];     // PICKLE_GREEDY_PROBE: full-head top-2 logits per row
  uint32_t probe_mix[kStepMaxTokens];   // PICKLE_GREEDY_PROBE: hash of the row's final BF16 hidden
  int32_t fb_rows;                      // exact fallback: rows rescored over the full vocabulary this step
  int32_t probe_pad_;
  // PICKLE_GREEDY_PROBE screen diagnostics per row (true top t = full-head argmax):
  int32_t probe_inset[kStepMaxTokens];     // t is in the screen's candidate set
  int32_t probe_rank_cta[kStepMaxTokens];  // tokens of t's stage-1 CTA with a higher proxy score
  int32_t probe_rank_glob[kStepMaxTokens]; // tokens of the vocabulary with a higher proxy score
  float probe_proxy_t[kStepMaxTokens];     // proxy score of t
  float probe_bound[kStepMaxTokens];       // bound on the dropped tokens' proxy scores
  float probe_err[kStepMaxTokens];         // max (full - proxy) over tokens within 4 logits of the top
  int32_t probe_fire[kStepMaxTokens];      // the fallback flag of this row
};

// Device scratch of the step (MTP bridge/AR bookkeeping).
struct alignas(16) StepScratch {
  int32_t alignment_ids[kStepMaxTokens];  // MTP bridge input tokens
  int32_t mtp_token[kStepMaxTokens];      // per-column MTP draft
  int32_t ar_positions[4];
  int32_t ar_token[4];
  int32_t bridge_pos;                     // in->positions[0] + out->accepted
  int32_t accept_done;                    // fused greedy verify column barrier (reset to 0)
  int32_t argmax_done[kStepMaxTokens];    // fused greedy argmax CTA barrier (reset to 0)
  unsigned long long argmax_key[kStepMaxTokens];  // fused greedy argmax winning key (reset to 0)
  int32_t screen_ids[kStepMaxTokens][kScreenSampledCands];
  float screen_scores[kStepMaxTokens][kScreenCands];
  int32_t screen_top_ids[kStepMaxTokens][64];
  // Exact greedy fallback (PICKLE_GREEDY_EXACT, sup-greedy-width): per row, an upper bound on the proxy
  // score of every token the screen dropped (ordered float bits, atomicMax over stage-1 CTAs; 0 = none).
  uint32_t screen_bound[kStepMaxTokens];
  uint32_t screen_bound_probe[kStepMaxTokens];  // same, read and reset by the diagnostic probe
  int32_t fire[kStepMaxTokens];                 // row needs a rescore (diagnostic copy for the probe)
  int32_t fb_done;                              // fallback CTA barrier (reset to 0)
  float cta_bound[kStepMaxTokens][kScreenCtas]; // per stage-1 CTA: bound on its dropped proxy scores
  unsigned long long win_key[kStepMaxTokens];   // stage-2 winner key of each row
};

// Device-resident distributions the MTP drafts were drawn from. next[i] belongs to
// out.mtp_drafts[i] and is read by the following step's acceptance; bridge[c] is the bridge
// column c's (the column of the accepted count becomes next[0]).
struct alignas(16) StepDraftDists {
  kernels::DraftDistribution bridge[kStepMaxTokens];
  kernels::DraftDistribution next[kStepMaxTokens];
};

// dst <- src, `bytes` a multiple of 16: step inputs/outputs between device memory and
// device-mapped host memory. A kernel moves them, not a memcpy: copy engines serve the expert-swap
// transfers, behind which a small upload waits 30-50 µs.
void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s);

// T = 1 bookkeeping after sample(): licensed = {sampled}, count 1, accepted 0, anchor = sampled,
// length += 1.
void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s);

// Optional verification diagnostics. No launch on the production path.
void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s);
// PICKLE_GREEDY_PROBE (diagnostic): top-2 ids and logits of each row -> out->probe_id/probe_v.
void step_logit_probe(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s);
void step_mix_probe(const __nv_bfloat16* mix, int32_t rows, StepOutDev* out, cudaStream_t s);
// PICKLE_GREEDY_PROBE screen diagnostics: needs full logits [rows][vocab] and proxy scores [rows][vocab].
void step_screen_probe(const float* logits, const float* proxy, int32_t rows, int32_t ncands,
                       StepOutDev* out, StepScratch* scratch, cudaStream_t s);
// Proxy scores of every token (diagnostic) into proxy [T][vocab]; same stage-1 math as the screen.
void step_screen_proxy_dump(const __nv_bfloat16* mix, int32_t T, const std::uint8_t* q2_codes,
                            const std::uint16_t* q2_scales, std::int32_t vocab, StepScratch* scratch,
                            bool top4, float* proxy, cudaStream_t s);

// After speculative_accept (verify, T = k + 1): GDN fold commit count = accepted + 1.
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s);

// MTP round transition: alignment_ids[j] = j < A ? in.tokens[j+1] : out.anchor (j < T);
// ar_positions[i] = in.positions[0] + A + 1 + i.
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s);

// dst[0] = src[A] for an FP32 [T][8192] stream tensor (A = out->accepted).
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s);

// Select accepted row A of MTP QSA state (X_mtp -> x_ar, plus q/qkv/q_idx/inj row A -> row 0)
// so MTP indexer_score_topk, qsa_attention, and w.o run at T = 1 instead of T = 4.
void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s);

// Record MTP draft slot `slot` (0..kMtpDrafts-1): out->mtp_drafts[slot] = scratch->ar_token[slot] =
// scratch->mtp_token[0]. When dst != nullptr and src != nullptr, also copies src row 0 -> dst.
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s);

// Fused raw-greedy (temperature <= 0, no penalties) T=1 argmax + finish_single (+ optional MTP
// transition) in one vectorized float4 launch (replaces 2-launch sample + finish_single + mtp_trans).
void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s);

// Fused raw-greedy verify argmax + greedy accept + length + GDN commit (+ optional MTP transition)
// in one vectorized float4 launch (replaces memset + argmax + memcpy + 2-launch accept + commit + trans).
void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s);

// Fused raw-greedy draft argmax + optional hidden copy (src -> dst) + ar_advance in one launch
// (replaces 2-launch sample_drafts + step_ar_advance).
void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s);

// Draft head construction: dst row i = src row vocab[i] (FP8 codes of k bytes + BF16 scale).
void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s);

// Runtime directional ablation (rank-1 or rank-2 when dir2/weight2 non-null) on a 4-stream GR delta:
//   X[t][s] += delta[t][s] - (*w1) * dot(d1, delta) * d1 - (*w2) * dot(d2, delta) * d2
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);

// Exact FP32 log-softmax top-K extraction per row (out_vals FP32 [rows][K], out_ids I32 [rows][K]).
void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s);

// Exact FP32 log-softmax gathered at ref_ids [rows][K] plus row argmax [rows].
void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s);


// Build group-64 2-bit packed proxy of FP8 lm_head at load time (~143 MiB).
void build_lm_head_q2_proxy(const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                            std::int32_t rows, std::int32_t k, std::uint8_t* q2_codes,
                            std::uint16_t* q2_scales, cudaStream_t s);

void step_screened_lm_head_greedy_decode_1(const __nv_bfloat16* mix,
                                           const std::uint8_t* q2_codes,
                                           const std::uint16_t* q2_scales,
                                           const std::uint8_t* lm_codes,
                                           const __nv_bfloat16* lm_scales, std::int32_t vocab,
                                           const StepInDev* in, StepOutDev* out,
                                           StepScratch* scratch,
                                           const kernels::SamplingConfig* config,
                                           bool do_mtp_transition, cudaStream_t s);

void step_screened_lm_head_greedy_verify_accept(
    const __nv_bfloat16* mix, std::int32_t T, const std::uint8_t* q2_codes,
    const std::uint16_t* q2_scales, const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
    std::int32_t vocab, const StepInDev* in, StepOutDev* out, StepScratch* scratch,
    kernels::GdnStepControl* gdn_control, const kernels::SamplingConfig* config,
    bool do_mtp_transition, cudaStream_t s);

void step_screened_lm_head_sampled_partial(
    const __nv_bfloat16* mix, std::int32_t T, const std::uint8_t* q2_codes,
    const std::uint16_t* q2_scales, const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
    std::int32_t vocab, const StepInDev* in, StepScratch* scratch,
    const kernels::SamplingConfig* config, void* sample_ws, std::size_t sample_ws_bytes,
    cudaStream_t s);

}  // namespace qwengine::model
