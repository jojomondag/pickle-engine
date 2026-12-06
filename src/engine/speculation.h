#pragma once

// Cost-model speculation controller (pure host logic).
//
// Each decode round verifies T = 1 + k tokens in one step: the next token plus k drafts from one
// source — MTP (up to 3 drafts produced by the previous step) or prompt lookup (up to 8 drafts).
// The controller picks the (source, k) maximizing expected committed tokens per second:
//
//   value(source, k) = (1 + Σ_{i=1..k} Π_{j=1..i} a_j) / L(1 + k)
//
// where a_j is the probability that draft j is accepted given drafts 1..j-1 were, and L(T) is the
// expected step latency at width T. k = 0 is plain decode (source None, T = 1). Exact ties
// (relative 1e-9) go to the smaller T; between sources at equal T, MTP wins.
//
// Latency model. A step of width T whose CPU expert tier worked C seconds takes
//
//   seconds = D (1 + γ T) + c C,        L(T) = D (1 + γ T) + c κ T
//
//  - D (seconds): the work every step does once (dense weights, head, drafting). It follows the
//    measured steps quickly (EMA α = 0.2 of the model's error): step time changes with the
//    engine's state and with other GPU work, and such changes hit every width alike. A per-width
//    estimate would charge them to the width in use, and a width abandoned for that reason would
//    keep its bad estimate for good.
//  - γ: GPU cost of one more token relative to D (its hot experts). Starts at 0.08 and is learned
//    from steps whose width differs from the recent ones.
//  - c: how much of the CPU tier's work delays the step (the GPU's own expert work hides the
//    rest). Starts at 0.7 and is learned from the step-to-step variation of C.
//  - κ (seconds per token): CPU-tier work per verified token, EMA (α = 0.05) of C / T. This is
//    what moves most between workloads (it follows the share of routed experts that are not on
//    the GPU), and every step measures it.
//  γ and c move by normalized LMS steps (rates 0.08 and 0.03) on the model's error, within
//  [0.01, 0.5] and [0, 1.5].
//  - Probes supply the widths γ is learned from, and observations of the acceptance positions the
//    best choice leaves out: a round verifies one draft fewer or one more than the best choice
//    (alternating, as available; never plain decode). Probes come at least 32 decisions apart,
//    and further apart (up to 128) the more throughput the model expects one to lose, so that
//    they cost at most 0.4% of it.
// Acceptance:
//  - MTP: per-position conditional acceptance averages a_1..a_3 starting at 0.7/0.65/0.65. A
//    round that offered n drafts and accepted m observes position i for i ≤ min(n, m + 1) only
//    (position i is observed only when 1..i-1 were accepted): 1 for i ≤ m, 0 for i = m + 1.
//    An observation moves a_i by 1/w_i of the difference, where the weight w_i counts the
//    position's observations (it starts at 10 and stops at 50) and loses 1% (down to 5) in
//    every round that does not offer the position. A long-observed estimate therefore moves
//    slowly (2% per observation), while one the controller stopped offering, which only probes
//    still observe, follows them quickly instead of keeping its last verdict.
//  - Prompt lookup: one per-token conditional acceptance EMA (α = 0.05) per window (8, 4, 2 — the
//    PromptLookup windows), starting at 0.8. A round's per-token probability is PromptLookup's
//    own estimate (exp(log_probability())) when the caller passes one in (0, 1]; otherwise the
//    EMA of the proposal's window, or the lowest window EMA when the window is unknown.
//
// Block drafts (DFlash2: seven drafts from one pass, already paid for in every step). The width
// is chosen like any other, among 1..7 drafts, with a model of its own:
//  - Latency: L(T) = D8 * shape[T], where shape is the measured step time of each width relative
//    to the full width (kBlockStepShape; not linear: the fifth token costs twice as much as the
//    fourth) and D8 follows the measured steps (EMA α = 0.2 of seconds / shape[T]). The shape is
//    fixed, so a noisy step cannot make one width look cheaper than it is.
//  - Acceptance: per-position conditional averages as for MTP (weights from 10 to 24). A position
//    the round did not observe moves 10% of the way to the pooled per-token acceptance (EMA
//    α = 0.05 over every observed draft), so the positions a narrow round leaves out follow the
//    text and the width opens again when the first drafts start being accepted.
//  - At least one draft is always verified: it keeps the estimates observed and costs under 7%
//    of a step.
//  - The whole block is verified unless a narrower width is expected to be more than 4% faster:
//    on code and SVG the widths 6 to 8 are within a percent of each other, and the estimates are
//    not that exact.
//  Measured on RTX 5090 (2026-12-05, tok/s, always 7 drafts → this rule): chat 470 → ~590,
//  prose 423 → ~530, SVG and code unchanged (they keep the full width). Re-measure the shape
//  with PICKLE_SPEC_K=<drafts> (fixed width) and PICKLE_SPEC_STATS=1 (per-width step times).
//
// Yield table (SEIS, PICKLE_SPEC_YIELD, default on; =0 disables). The model above optimises the
// expected tokens per step over an analytic latency and acceptance model; the yield table measures
// the objective directly. Every recorded round that pairs with its measured step adds
// tokens / step milliseconds = (1 + accepted) / (1000 T step seconds) to a cell keyed by
//   (source, confidence bucket, verify width),
// where the bucket bins the round's *observed* draft acceptance (accepted / offered) into
// kYieldBuckets bins; decide() predicts that acceptance and reads the matching row, so a measured
// cell always describes the acceptance level it is used for. A
// cell is a running mean for its first rounds and an EMA (α = 0.05) after that. decide() scores
// each candidate with the cell blended toward the analytic model as if the model were
// kYieldPrior pseudo-observations, so an unmeasured cell is exactly the old behaviour and a
// measured one takes over as it fills. The full-block margin (4%) is skipped once the winning
// cell has kYieldTrust observations: there the measurement, not the model, decides.
// Under sampling (PICKLE_YIELD_SAMPLED, default on; =0 = greedy-only) the same table steers the
// sampled rounds too: there is no per-round confidence (the drafter's probability is not the
// sampled acceptance), so the bucket is the running pooled acceptance `pooled_`. A cell overrides
// the model only where it has observations, so an unmeasured sampling round is the old behaviour.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace qwengine::engine {

enum class SpeculationMode { Auto, Mtp, DFlash, Lookup, None };
enum class SpecSource { None, Mtp, Lookup };

// Parses "auto" | "mtp" | "dflash" | "lookup" | "none".
std::optional<SpeculationMode> parse_speculation_mode(std::string_view s);
const char* to_string(SpeculationMode m);
const char* to_string(SpecSource s);

struct SpecDecision {
  SpecSource source = SpecSource::None;
  int k = 0;              // drafts to verify; step width T = 1 + k
  double value = 0.0;     // expected committed tokens per second of the choice
  bool probe = false;     // a probe round: one draft off the best choice
  int width() const { return 1 + k; }
};

struct SpecSourceStats {
  uint64_t decisions = 0;        // rounds decide() chose this source (None: plain decode)
  uint64_t rounds = 0;           // outcomes recorded
  uint64_t drafts_offered = 0;
  uint64_t drafts_accepted = 0;
  // Committed tokens per recorded round (accepted drafts + the verified token).
  double tokens_per_round() const {
    return rounds ? double(drafts_accepted + rounds) / double(rounds) : 0.0;
  }
  double acceptance() const {
    return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
  }
};

class SpeculationController {
 public:
  static constexpr int kMaxWidth = 8;
  static constexpr int kMaxMtpDrafts = 3;
  static constexpr int kMaxDflashDrafts = 7;
  static constexpr int kMaxModelDrafts = 7;
  static constexpr int kMaxLookupDrafts = 7;
  static constexpr std::array<int, 3> kLookupWindows{8, 4, 2};
  static constexpr std::array<double, kMaxModelDrafts> kMtpAcceptance{
      0.7, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45};
  static constexpr std::array<double, kMaxModelDrafts> kDflashAcceptance{
      0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68};
  // Step time of width T = 1..8 relative to T = 8 with DFlash2 drafting (RTX 5090, 2026-12-05).
  static constexpr std::array<double, kMaxWidth> kBlockStepShape{
      0.625, 0.666, 0.716, 0.763, 0.865, 0.911, 0.950, 1.0};
  static constexpr double kBlockStepSeconds = 0.0047;  // D8 before any measurement
  static constexpr double kBlockMaxWeight = 24.0;
  static constexpr double kPooledAlpha = 0.05;         // pooled per-token acceptance
  static constexpr double kPooledStart = 0.8;
  static constexpr double kUnobservedDrift = 0.10;     // per round, toward the pooled acceptance
  static constexpr double kBlockFullMargin = 0.04;     // gain a narrower width must promise
  static constexpr double kStartWeight = 10.0;   // observations a starting value counts as
  static constexpr double kMaxWeight = 50.0, kMinWeight = 5.0;
  static constexpr double kWeightDecay = 0.99;   // per round that does not offer the position
  static constexpr double kLookupAlpha = 0.05;   // lookup window EMAs
  // Latency model before any measurement (pure GPU NVFP4 on RTX 5090).
  static constexpr double kBaseSeconds = 0.0035;     // D
  static constexpr double kTokenShare = 0.06;        // γ
  static constexpr double kCpuDelay = 0.0;           // c (unused on GPU-resident path)
  static constexpr double kCpuTokenSeconds = 0.0;    // κ
  static constexpr double kBaseAlpha = 0.2;      // D, and the recent width and CPU work
  static constexpr double kCpuTokenAlpha = 0.05; // κ
  static constexpr double kTokenShareRate = 0.08;
  static constexpr double kCpuDelayRate = 0.03;
  static constexpr double kMinTokenShare = 0.01, kMaxTokenShare = 0.5;
  static constexpr double kMaxCpuDelay = 1.5;
  static constexpr int kProbeInterval = 32;      // least decisions between probes
  static constexpr int kMaxProbeInterval = 128;
  static constexpr double kProbeBudget = 0.004;  // share of throughput probes may cost
  // Per-round draft confidence (PICKLE_ROUND_CONF): conf_ema_[i] is the EMA of slot i's
  // selected-token probability; a position's acceptance estimate is scaled by
  // conf_i / conf_ema_i once it has been seen kConfWarmup times.
  static constexpr double kConfEmaAlpha = 0.05;
  static constexpr int kConfWarmup = 4;
  static constexpr double kConfFloor = 0.02, kConfCeil = 0.98;
  // Wezgine's calibrated variant (PICKLE_CONF_GAMMA, default 0 = off): the same
  // conf_i / conf_ema_i ratio but raised to the power gamma and clamped to [0.15, 2.5]
  // before it scales the acceptance estimate (wezgine 2333144 used gamma = 1.25).
  static constexpr double kConfRatioFloor = 0.15, kConfRatioCeil = 2.5;
  static constexpr double kConfGammaFloor = 0.02, kConfGammaCeil = 0.99;
  // Yield table (PICKLE_SPEC_YIELD, default off): measured tokens per step millisecond per
  // (source, confidence bucket, width).
  static constexpr int kYieldBuckets = 5;          // bins of the draft acceptance rate
  static constexpr double kYieldPrior = 8.0;       // pseudo-samples the analytic model counts as
  static constexpr double kYieldTrust = 6.0;       // samples a cell needs to outrank the margin
  static constexpr double kYieldCellAlpha = 0.05;  // EMA once a cell has warmed up
  static constexpr int kYieldMinBucket = 3;        // only trust the yield table at high confidence
  // The margin of the measured yield over the model's expected value that overrides a width
  // (PICKLE_YIELD_MARGIN, default 0.05 = 5%). A cell only takes over when it promises clearly
  // more; inside the margin the model decides. Protects against the feedback loop: a narrower
  // width measures higher tokens/ms than the model expected (fewer tokens than the model
  // predicted, cheap step), which pulls the width narrower again, until it collapses to the
  // cheapest narrow width (iter24: real_code acceptance 0.372 -> 0.328).
  static constexpr double kYieldMarginDefault = 0.05;
  // The margin of the observed-acceptance bucket above the predicted one that overrides a width
  // (PICKLE_BUCKET_MARGIN, default 0.10 = 10%). The bucket is computed from the model's own
  // estimates, so a width measured at a HIGHER acceptance than the model predicted gets scored in
  // the wrong (lower) bucket; the override keeps the model instead of the wrong-bucket cell.
  static constexpr double kBucketMarginDefault = 0.10;
  static constexpr std::size_t kNoCell = std::size_t(-1);  // not a cell the table keeps

  explicit SpeculationController(SpeculationMode mode, int max_mtp = kMaxMtpDrafts,
                                 int max_lookup = kMaxLookupDrafts);

  // Chooses the source and draft count for the next round. `*_available` are the drafts the
  // sources can supply now; `lookup_token_prob` is PromptLookup's per-token probability
  // (exp(log_probability())), or ≤ 0 / NaN to use the window EMA of `lookup_window` (8, 4, 2;
  // 0 = unknown). Pinned modes only consider their own source (None → always plain decode).
  // `block_conf` (on by default for block drafts; PICKLE_ROUND_CONF=0 disables): this round's
  // per-slot draft confidence (selected-token probability, slot i = block_conf[i]); scales each
  // position's conditional-acceptance estimate by conf_i / conf_ema_i. nullptr or conf ≤ 0 → old
  // behaviour.
  SpecDecision decide(int mtp_drafts_available, int lookup_drafts_available, float lookup_token_prob,
                      int lookup_window = 0, const float* block_conf = nullptr,
                      bool greedy = true);

  // Measured wall time of one verify/decode step of width T (1..9) and the time its CPU expert
  // tier worked (summed over the layers).
  void record_step(int T, double seconds, double cpu_seconds);
  // Outcome of a round that verified `offered` drafts of which the first `accepted` matched.
  void record_mtp_outcome(int offered, int accepted);
  void record_lookup_outcome(int window, int offered, int accepted);
  // A plain decode round (k = 0) committed one token.
  void record_plain_round();

  // Model state.
  double step_latency(int T) const;  // L(T) as used by decide()
  double base_seconds() const { return base_; }             // D (block drafts: D8)
  double pooled_acceptance() const { return pooled_; }
  bool block_drafts() const { return block_drafts_; }
  double token_share() const { return token_share_; }       // γ
  double cpu_delay() const { return cpu_delay_; }           // c
  double cpu_token_seconds() const { return cpu_token_; }   // κ
  uint64_t steps_measured(int T) const { return measured_[size_t(T - 1)]; }
  double mtp_acceptance(int position) const { return mtp_accept_[size_t(position - 1)]; }  // 1..3
  double lookup_acceptance(int window) const;                                             // 8/4/2
  double expected_value(SpecSource source, int k, double lookup_token_prob = 0.0) const;

  // Yield table (PICKLE_SPEC_YIELD, default off): measured tokens per millisecond of one step of `width`
  // drafts from `source` in confidence `bucket` (0 when the cell has no observations).
  double yield_tokens_per_ms(SpecSource source, int bucket, int width) const;
  uint64_t yield_samples(SpecSource source, int bucket, int width) const;
  int confidence_bucket() const { return bucket_; }
  bool yield_sampled() const { return yield_sampled_; }
  double yield_margin() const { return yield_margin_; }
  double bucket_margin() const { return bucket_margin_; }
  bool yield_enabled() const { return yield_enabled_; }

  SpeculationMode mode() const { return mode_; }
  double conf_gamma() const { return conf_gamma_; }
  const SpecSourceStats& stats(SpecSource s) const { return stats_[size_t(s)]; }
  uint64_t probes() const { return probes_; }
  // Committed tokens per round over all recorded rounds.
  double tokens_per_round() const;

 private:
  static int window_index(int window);
  double lookup_prob(float token_prob, int window) const;
  // Expected committed tokens of `k` drafts from `source` (lookup at per-token probability p);
  // `a_override` replaces the per-position acceptance estimates (per-round confidence).
  double expected_tokens(SpecSource source, int k, double p,
                         const double* a_override = nullptr) const;
  // MTP positions past `offered` were not offered this round: their weights decay.
  void age_mtp(int offered);
  // (source, bucket, width) → cell offset, or kNoCell for a cell the table does not keep.
  static std::size_t yield_cell(SpecSource source, int bucket, int width);
  static int bucket_of(double mean_acceptance);
  void record_yield(SpecSource source, int bucket, int width, double tokens, double seconds);

  SpeculationMode mode_;
  int max_mtp_;
  int max_lookup_;
  bool block_drafts_ = false;  // the model source drafts a whole block (DFlash2)
  double pooled_ = kPooledStart;
  double base_ = kBaseSeconds;
  double token_share_ = kTokenShare;
  double cpu_delay_ = kCpuDelay;
  double cpu_token_ = kCpuTokenSeconds;
  double recent_width_ = 1.0;  // EMAs of the measured widths and CPU-tier seconds
  double recent_cpu_ = 0.0;
  bool measured_any_ = false;
  std::array<uint64_t, kMaxWidth> measured_{};
  std::array<double, kMaxModelDrafts> mtp_accept_ = kMtpAcceptance;
  std::array<double, kMaxModelDrafts> mtp_weight_{kStartWeight, kStartWeight, kStartWeight,
                                                  kStartWeight, kStartWeight, kStartWeight,
                                                  kStartWeight};
  std::array<double, kLookupWindows.size()> lookup_accept_{0.8, 0.8, 0.8};
  std::array<SpecSourceStats, 3> stats_{};
  int forced_k_ = -1;  // PICKLE_SPEC_K: always offer this many model drafts (measurements only)
  bool round_conf_ = true;   // PICKLE_ROUND_CONF=0 disables: per-round draft confidence in the width
  bool dflash_lookup_ = true;  // PICKLE_DFLASH_LOOKUP=0 disables: suffix lookup competing with
                               // the DFlash2 block drafts (roadmap lever #7)
  double conf_gamma_ = 1.25;   // PICKLE_CONF_GAMMA: wezgine's power calibration of the
                               // confidence ratio (default 1.25; 0 = linear = the iter13 behaviour)
  std::array<double, kMaxModelDrafts> conf_ema_{};
  std::array<uint32_t, kMaxModelDrafts> conf_seen_{};
  // Yield table (PICKLE_SPEC_YIELD): cells [source (Mtp, Lookup)][bucket][width 1..8] and their
  // observation counts. pending_* carries the round recorded last to the step time that arrives
  // with the next record_step().
  std::array<double, 2 * kYieldBuckets * kMaxWidth> yield_{};
  std::array<uint32_t, 2 * kYieldBuckets * kMaxWidth> yield_n_{};
  bool yield_enabled_ = true;
  bool yield_sampled_ = false;  // PICKLE_YIELD_SAMPLED=1: the yield table steers sampling too
                                // (default off: the measured cells under sampling describe a
                                // narrower regime and collapse the width — iter24)
  double yield_margin_ = kYieldMarginDefault;  // PICKLE_YIELD_MARGIN: measured-over-model margin
  double bucket_margin_ = kBucketMarginDefault;  // PICKLE_BUCKET_MARGIN: observed-over-predicted
  int bucket_ = kYieldBuckets - 1;
  int last_accept_ = 0;   // the last recorded round's accepted drafts (bucket-margin check)
  int last_offered_ = 0;  // the last recorded round's offered drafts
  SpecSource pending_source_ = SpecSource::None;
  int pending_width_ = 0;
  int pending_bucket_ = 0;
  double pending_tokens_ = 0.0;
  int since_probe_ = 0;
  bool probe_wider_ = false;  // the direction the next probe tries first
  uint64_t probes_ = 0;
};

}  // namespace qwengine::engine
