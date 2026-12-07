#pragma once

// Decode/verify steps. One CUDA graph per width T (1..8) runs: input refresh, embedding, the 40
// layers (decode or verify pass), final mixer + lm_head, sampling or speculative acceptance, the
// GDN/PLE folds, and (when MTP is enabled) the MTP bridge plus two autoregressive draft steps,
// then stores the step outputs in device-mapped host memory. PLE n-gram rows are staged in
// device-mapped host memory before graph launch (zero host launches inside a step).
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace qwengine::model {

struct StepResult {
  int32_t licensed[kStepMaxTokens] = {};
  int32_t count = 0;     // licensed tokens (accepted + 1)
  int32_t accepted = 0;  // accepted drafts
  int32_t mtp_drafts[kStepMaxTokens] = {};
    float mtp_conf[kStepMaxTokens]{};
  int32_t mtp_count = 0;  // valid drafts; zero when drafting would exceed the context
  float target_gap[kStepMaxTokens] = {};  // populated only with logit diagnostics enabled
  float draft_conf[kStepMaxTokens] = {};  // DFlash2: selected-token prob per draft slot (0 = none)
  int32_t probe_id[kStepMaxTokens][2] = {};  // PICKLE_GREEDY_PROBE: full-head top-2 per row
  float probe_v[kStepMaxTokens][2] = {};
  uint32_t probe_mix[kStepMaxTokens] = {};
  int32_t fb_rows = 0;  // PICKLE_GREEDY_EXACT: rows rescored over the full vocabulary this step
  int32_t probe_inset[kStepMaxTokens] = {};
  int32_t probe_rank_cta[kStepMaxTokens] = {};
  int32_t probe_rank_glob[kStepMaxTokens] = {};
  float probe_proxy_t[kStepMaxTokens] = {};
  float probe_bound[kStepMaxTokens] = {};
  float probe_err[kStepMaxTokens] = {};
  int32_t probe_fire[kStepMaxTokens] = {};
  double seconds = 0;    // launch -> outputs available
  [[nodiscard]] std::span<const int32_t> tokens() const { return {licensed, std::size_t(count)}; }
};

// PICKLE_GREEDY_PROBE=1 (diagnostic): every step also runs the full lm_head and reports each row's
// top-2 ids and logits in StepResult::probe_id/probe_v.
bool greedy_probe();

class StepRunner {
 public:
  StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
             bool dflash = false);
  StepRunner(const StepRunner&) = delete;
  StepRunner& operator=(const StepRunner&) = delete;

  [[nodiscard]] bool mtp() const noexcept { return mtp_; }
  [[nodiscard]] bool dflash() const noexcept { return dflash_; }

  // Sampling parameters for the request; resets the generated-token counts (penalties).
  void set_sampling(const kernels::SamplingConfig& config);

  // After a prefill: logits of the last prefilled row, sample the first generated token, and
  // (MTP) bridge + draft. `length` = committed tokens (= prompt length).
  StepResult first_token(int32_t length);
  // PICKLE_PREFILL_TIMING=2: FNV-1a hash of the first-token logits row (exactness checks).
  [[nodiscard]] uint64_t first_logits_hash() const noexcept { return first_logits_hash_; }

  // One decode (k = 0) or verify step: tokens [anchor, drafts[0..k)] at positions
  // rt.position() .. +k. Commits the licensed tokens into the runtime (position/history).
  // `mtp_drafts`: the drafts are the first k MTP drafts of the previous result, in order; a
  // sampling request then accepts them against the distributions they were drawn from
  // (kernels::speculative_accept). The caller must choose them without looking at them:
  // offering the previous MTP drafts only for some of their values would bias the output.
  StepResult step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts = false);

  // Drops captured graphs (e.g. after the KV/state buffers were reallocated).
  void reset_graphs();
  void warmup_graphs();

 private:
  uint64_t first_logits_hash_ = 0;
  void enqueue_step(int32_t T, cudaStream_t s, bool draft);
  void enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done);
  void draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                    kernels::DraftDistribution* dist, cudaStream_t s);
  void draft_and_advance(const int32_t* position, int32_t slot, kernels::DraftDistribution* dist,
                         const float* src_hidden, float* dst_hidden, cudaStream_t s);
  StepResult finish(double seconds, bool draft);

  ModelRuntime& rt_;
  bool use_graphs_;
  bool mtp_;
  bool dflash_;
  bool logit_diagnostics_;
  bool raw_greedy_ = true;
  DeviceBuffer dev_;
  DeviceBuffer probe_proxy_;  // PICKLE_GREEDY_PROBE: proxy scores [8][vocab]
  MappedHostBuffer host_;  // StepInDev, then StepOutDev
  StepInDev* in_dev_ = nullptr;
  StepOutDev* out_dev_ = nullptr;
  StepScratch* scratch_ = nullptr;
  StepDraftDists* dists_ = nullptr;
  kernels::SamplingConfig* config_dev_ = nullptr;
  int32_t* token_counts_ = nullptr;
  float* x_ar_ = nullptr;
  StepInDev* in_host_ = nullptr;
  StepOutDev* out_host_ = nullptr;
  const StepInDev* in_mapped_ = nullptr;  // device aliases of in_host_ / out_host_
  StepOutDev* out_mapped_ = nullptr;
  std::array<int32_t, kStepMaxTokens> last_mtp_{};  // drafts of the previous result (dists_->next)
  int32_t last_mtp_count_ = 0;
  // Captured graphs per width, one set for raw greedy and one for sampling (the two capture
  // different kernels); requests that alternate between the modes keep both.
  using GraphSet = std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>;
  std::array<GraphSet, 2> graphs_{};
};

}  // namespace qwengine::model
