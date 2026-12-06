#include "engine/speculation.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "text/prompt_lookup.h"

namespace qwengine::engine {

static_assert(SpeculationController::kLookupWindows[0] == int(text::PromptLookup::kWindows[0]) &&
                  SpeculationController::kLookupWindows[1] == int(text::PromptLookup::kWindows[1]) &&
                  SpeculationController::kLookupWindows[2] == int(text::PromptLookup::kWindows[2]),
              "lookup windows must match PromptLookup");
static_assert(1 + SpeculationController::kMaxLookupDrafts <= SpeculationController::kMaxWidth);

std::optional<SpeculationMode> parse_speculation_mode(std::string_view s) {
  if (s == "auto") return SpeculationMode::Auto;
  if (s == "mtp") return SpeculationMode::Mtp;
  if (s == "dflash") return SpeculationMode::DFlash;
  if (s == "lookup") return SpeculationMode::Lookup;
  if (s == "none") return SpeculationMode::None;
  return std::nullopt;
}

const char* to_string(SpeculationMode m) {
  switch (m) {
    case SpeculationMode::Auto: return "auto";
    case SpeculationMode::Mtp: return "mtp";
    case SpeculationMode::DFlash: return "dflash";
    case SpeculationMode::Lookup: return "lookup";
    case SpeculationMode::None: return "none";
  }
  return "?";
}

const char* to_string(SpecSource s) {
  switch (s) {
    case SpecSource::None: return "none";
    case SpecSource::Mtp: return "mtp";
    case SpecSource::Lookup: return "lookup";
  }
  return "?";
}

SpeculationController::SpeculationController(SpeculationMode mode, int max_mtp, int max_lookup)
    : mode_(mode),
      max_mtp_(std::clamp(max_mtp, 0, kMaxModelDrafts)),
      max_lookup_(std::clamp(max_lookup, 0, kMaxLookupDrafts)) {
  if (mode_ == SpeculationMode::DFlash || max_mtp_ > kMaxMtpDrafts) {
    mtp_accept_ = kDflashAcceptance;
  }
  if (max_mtp_ > kMaxMtpDrafts) {
    block_drafts_ = true;
    base_ = kBlockStepSeconds;
  }
  if (const char* forced = std::getenv("PICKLE_SPEC_K"); forced && *forced) {
    forced_k_ = std::clamp(std::atoi(forced), 0, kMaxModelDrafts);
  }
  // Per-round draft confidence (default on for block drafts; PICKLE_ROUND_CONF=0 disables).
  if (const char* rc = std::getenv("PICKLE_ROUND_CONF"); rc && std::atoi(rc) == 0) {
    round_conf_ = false;
  }
  // Suffix lookup competes with the block drafts in DFlash mode (default on;
  // PICKLE_DFLASH_LOOKUP=0 disables). The engine proposes lookup drafts only under the same gate.
  if (const char* dl = std::getenv("PICKLE_DFLASH_LOOKUP"); dl && std::atoi(dl) == 0) {
    dflash_lookup_ = false;
  }
  // Wezgine's calibrated confidence scaling (PICKLE_CONF_GAMMA, default 1.25 = wezgine 2333144;
  // 0 = off = the linear iter13 behaviour). Aidator A/B (iter22): gamma 1.25 real 859.2 vs 837.9
  // linear, real_mixed 1028.7 vs 986.2, acceptance chat 0.444 -> 0.457. Desktop confirms (790.1 vs
  // 768.9). =0 restores the old linear scaling.
  conf_gamma_ = 1.25;
  if (const char* g = std::getenv("PICKLE_CONF_GAMMA"); g && *g) {
    conf_gamma_ = std::atof(g);
  }
}

int SpeculationController::window_index(int window) {
  for (size_t i = 0; i < kLookupWindows.size(); ++i)
    if (kLookupWindows[i] == window) return int(i);
  return -1;
}

double SpeculationController::lookup_acceptance(int window) const {
  const int i = window_index(window);
  return i >= 0 ? lookup_accept_[size_t(i)] : *std::min_element(lookup_accept_.begin(), lookup_accept_.end());
}

double SpeculationController::lookup_prob(float token_prob, int window) const {
  if (token_prob > 0.0f && token_prob <= 1.0f) return double(token_prob);  // false for NaN
  return lookup_acceptance(window);
}

double SpeculationController::step_latency(int T) const {
  if (block_drafts_) return base_ * kBlockStepShape[size_t(std::clamp(T, 1, kMaxWidth) - 1)];
  const double t = double(std::clamp(T, 1, kMaxWidth));
  return base_ * (1.0 + token_share_ * t) + cpu_delay_ * cpu_token_ * t;
}

double SpeculationController::expected_tokens(SpecSource source, int k, double p,
                                              const double* a_override) const {
  double tokens = 1.0, run = 1.0;
  if (source == SpecSource::Mtp) {
    for (int i = 0; i < std::clamp(k, 0, max_mtp_); ++i) {
      const double a = (a_override != nullptr) ? a_override[size_t(i)] : mtp_accept_[size_t(i)];
      tokens += (run *= a);
    }
  } else if (source == SpecSource::Lookup) {
    for (int i = 0; i < std::clamp(k, 0, kMaxLookupDrafts); ++i) tokens += (run *= p);
  }
  return tokens;
}

double SpeculationController::expected_value(SpecSource source, int k, double lookup_token_prob) const {
  if (source == SpecSource::Mtp) k = std::clamp(k, 0, max_mtp_);
  else if (source == SpecSource::Lookup) k = std::clamp(k, 0, kMaxLookupDrafts);
  else k = 0;
  return expected_tokens(source, k, lookup_prob(float(lookup_token_prob), 0)) / step_latency(1 + k);
}

SpecDecision SpeculationController::decide(int mtp_drafts_available, int lookup_drafts_available,
                                           float lookup_token_prob, int lookup_window,
                                           const float* block_conf) {
  const bool use_mtp = mode_ == SpeculationMode::Auto || mode_ == SpeculationMode::Mtp ||
                       mode_ == SpeculationMode::DFlash;
  const bool use_lookup = mode_ == SpeculationMode::Auto || mode_ == SpeculationMode::Lookup ||
                          (mode_ == SpeculationMode::DFlash && dflash_lookup_);
  const int kmtp = use_mtp ? std::clamp(mtp_drafts_available, 0, max_mtp_) : 0;
  const int klook = use_lookup ? std::clamp(lookup_drafts_available, 0, max_lookup_) : 0;
  const double p = lookup_prob(lookup_token_prob, lookup_window);
  // Per-round draft confidence (PICKLE_ROUND_CONF, block drafts): scale each position's running
  // conditional-acceptance estimate by this round's selected-token probability relative to its
  // recent mean. The EMA learns first (kConfWarmup rounds) and moves with kConfEmaAlpha; a slot
  // without a confidence (≤ 0) or still warming keeps its running estimate.
  double round_a[kMaxModelDrafts];
  const bool use_round_conf = block_drafts_ && round_conf_ && block_conf != nullptr;
  for (int i = 0; i < kMaxModelDrafts; ++i) round_a[size_t(i)] = mtp_accept_[size_t(i)];
  if (use_round_conf) {
    for (int i = 0; i < kMaxModelDrafts; ++i) {
      const float c = block_conf[size_t(i)];
      if (!(c > 0.0f)) continue;
      const double ema = conf_ema_[size_t(i)];
      if (conf_seen_[size_t(i)] >= kConfWarmup && ema > 1e-6) {
        double ratio = double(c) / ema;
        if (conf_gamma_ > 0.0) {
          // Wezgine's calibration: the ratio raised to gamma, clamped to [kConfRatioFloor,
          // kConfRatioCeil]; the result is clamped to [kConfGammaFloor, kConfGammaCeil].
          ratio = std::pow(std::clamp(ratio, kConfRatioFloor, kConfRatioCeil), conf_gamma_);
          round_a[size_t(i)] = std::clamp(mtp_accept_[size_t(i)] * ratio,
                                          kConfGammaFloor, kConfGammaCeil);
        } else {
          round_a[size_t(i)] = std::clamp(mtp_accept_[size_t(i)] * ratio,
                                          kConfFloor, kConfCeil);
        }
      }
      conf_ema_[size_t(i)] =
          conf_seen_[size_t(i)] == 0 ? double(c)
                                     : ema + kConfEmaAlpha * (double(c) - ema);
      ++conf_seen_[size_t(i)];
    }
  }
  const auto value = [&](SpecSource source, int k) {
    return expected_tokens(source, k, p,
                           (source == SpecSource::Mtp && use_round_conf) ? round_a : nullptr) /
           step_latency(1 + k);
  };

  if (forced_k_ >= 0) {
    const int k = std::min(forced_k_, kmtp);
    SpecDecision d{k > 0 ? SpecSource::Mtp : SpecSource::None, k,
                   k > 0 ? value(SpecSource::Mtp, k) : 1.0 / step_latency(1)};
    ++stats_[size_t(d.source)].decisions;
    return d;
  }
  if (mode_ == SpeculationMode::DFlash && !block_drafts_) {
    SpecDecision d{kmtp > 0 ? SpecSource::Mtp : SpecSource::None, kmtp,
                   kmtp > 0 ? value(SpecSource::Mtp, kmtp) : 1.0 / step_latency(1)};
    ++stats_[size_t(d.source)].decisions;
    return d;
  }

  SpecDecision best{SpecSource::None, 0, 1.0 / step_latency(1)};
  const bool dflash_mode = block_drafts_;
  // Walk widths in increasing order; a candidate must beat the best by a relative margin, so
  // ties keep the smaller T (and MTP over lookup at equal T). Block drafts compete at every
  // width too (see the header): verifying all seven costs 30% more than verifying three, which
  // only pays when most of them are accepted.
  for (int k = 1; k <= std::max(kmtp, klook); ++k) {
    if (k <= kmtp) {
      const double v = value(SpecSource::Mtp, k);
      if (v > best.value * (1.0 + 1e-9)) best = {SpecSource::Mtp, k, v};
    }
    if (k <= klook) {
      const double v = value(SpecSource::Lookup, k);
      if (v > best.value * (1.0 + 1e-9)) best = {SpecSource::Lookup, k, v};
    }
  }
  // Block drafts are already computed: always verify at least one, which keeps the acceptance
  // estimates observed.
  if (dflash_mode && best.source == SpecSource::None && kmtp > 0) {
    best = {SpecSource::Mtp, 1, value(SpecSource::Mtp, 1)};
  }
  // ... and all of them unless a narrower width promises a clear gain.
  if (dflash_mode && best.source == SpecSource::Mtp && best.k < kmtp) {
    const double full = value(SpecSource::Mtp, kmtp);
    if (full >= best.value * (1.0 - kBlockFullMargin)) best = {SpecSource::Mtp, kmtp, full};
  }
  // Probe: one draft more or fewer than the best choice, from its source (from plain decode: the
  // first draft of a source that has one), so that γ keeps being observed. The rounds between
  // probes grow with the throughput the model expects a probe to lose, which keeps that loss
  // within kProbeBudget.
  if (!dflash_mode && (kmtp > 0 || klook > 0) && ++since_probe_ >= kProbeInterval) {
    const SpecSource source = best.source != SpecSource::None
                                  ? best.source
                                  : (kmtp > 0 ? SpecSource::Mtp : SpecSource::Lookup);
    const int available = source == SpecSource::Mtp ? kmtp : klook;
    const int wider = best.k + 1 <= available ? best.k + 1 : 0;
    const int narrower = best.k - 1 >= 1 ? best.k - 1 : 0;
    const int k = probe_wider_ ? (wider ? wider : narrower) : (narrower ? narrower : wider);
    if (k > 0) {
      const double probe_value = value(source, k);
      // Tokens the best choice commits during the probe's step, less the probe's own, in rounds
      // of the best choice.
      const double lost_rounds =
          std::max(0.0, best.value - probe_value) * step_latency(1 + k) /
          (best.value * step_latency(1 + best.k));
      const double interval = std::min(double(kMaxProbeInterval), lost_rounds / kProbeBudget);
      if (double(since_probe_) >= interval) {
        probe_wider_ = k < best.k;
        best = {source, k, probe_value, true};
        since_probe_ = 0;
        ++probes_;
      }
    }
  }
  ++stats_[size_t(best.source)].decisions;
  return best;
}

void SpeculationController::record_step(int T, double seconds, double cpu_seconds) {
  if (T < 1 || T > kMaxWidth || !(seconds > 0.0) || !std::isfinite(seconds)) return;
  if (!(cpu_seconds >= 0.0) || !std::isfinite(cpu_seconds)) cpu_seconds = 0.0;
  ++measured_[size_t(T - 1)];
  if (block_drafts_) {
    // One level for all widths; the fixed shape carries the differences between them.
    const double level = seconds / kBlockStepShape[size_t(T - 1)];
    base_ = measured_any_ ? std::max(1e-6, base_ + kBaseAlpha * (level - base_)) : level;
    measured_any_ = true;
    return;
  }
  const double t = double(T);
  if (!measured_any_) {
    // The first step sets the level and the CPU work per token.
    base_ = std::max(0.1 * seconds, seconds - cpu_delay_ * cpu_seconds) / (1.0 + token_share_ * t);
    cpu_token_ = cpu_seconds / t;
    recent_width_ = t;
    recent_cpu_ = cpu_seconds;
    measured_any_ = true;
    return;
  }
  const double error = seconds - (base_ * (1.0 + token_share_ * t) + cpu_delay_ * cpu_seconds);
  // Normalized LMS: c from this step's CPU work against the recent steps', γ from its width
  // against theirs (the regularizers keep steps near the recent values from moving them).
  const double dc = cpu_seconds - recent_cpu_;
  const double dt = t - recent_width_;
  const double c_floor = 0.05 * base_;
  cpu_delay_ = std::clamp(cpu_delay_ + kCpuDelayRate * error * dc / (dc * dc + c_floor * c_floor),
                          0.0, kMaxCpuDelay);
  if (std::fabs(dt) >= 0.5)
    token_share_ = std::clamp(token_share_ + kTokenShareRate * error * dt / (base_ * (dt * dt + 0.25)),
                              kMinTokenShare, kMaxTokenShare);
  base_ = std::max(1e-6, base_ + kBaseAlpha * error / (1.0 + token_share_ * t));
  cpu_token_ += kCpuTokenAlpha * (cpu_seconds / t - cpu_token_);
  recent_width_ += kBaseAlpha * (t - recent_width_);
  recent_cpu_ += kBaseAlpha * (cpu_seconds - recent_cpu_);
}

void SpeculationController::age_mtp(int offered) {
  for (int i = std::max(offered, 0); i < max_mtp_; ++i)
    mtp_weight_[size_t(i)] = std::max(kMinWeight, mtp_weight_[size_t(i)] * kWeightDecay);
}

// A round that offered `offered` drafts and accepted the first `accepted` observes position i
// (1-based) only if 1..i-1 were accepted: positions 1..min(offered, accepted + 1), 1 if accepted
// and 0 for the first rejection.
void SpeculationController::record_mtp_outcome(int offered, int accepted) {
  if (offered <= 0) return;
  accepted = std::clamp(accepted, 0, offered);
  const int observed = std::min({offered, accepted + 1, max_mtp_});
  for (int i = 0; i < observed; ++i) {
    const double outcome = i < accepted ? 1.0 : 0.0;
    double& w = mtp_weight_[size_t(i)];
    w = std::min(block_drafts_ ? kBlockMaxWeight : kMaxWeight, w + 1.0);
    mtp_accept_[size_t(i)] += (outcome - mtp_accept_[size_t(i)]) / w;
    pooled_ += kPooledAlpha * (outcome - pooled_);
  }
  if (block_drafts_) {
    for (int i = observed; i < max_mtp_; ++i)
      mtp_accept_[size_t(i)] += kUnobservedDrift * (pooled_ - mtp_accept_[size_t(i)]);
  } else {
    age_mtp(offered);
  }
  auto& s = stats_[size_t(SpecSource::Mtp)];
  ++s.rounds;
  s.drafts_offered += uint64_t(offered);
  s.drafts_accepted += uint64_t(accepted);
}

void SpeculationController::record_lookup_outcome(int window, int offered, int accepted) {
  if (offered <= 0) return;
  accepted = std::clamp(accepted, 0, offered);
  if (const int w = window_index(window); w >= 0) {
    // One per-token estimate: every observed token of the round updates it.
    double& a = lookup_accept_[size_t(w)];
    for (int i = 1; i <= std::min(offered, accepted + 1); ++i) a += kLookupAlpha * ((i <= accepted ? 1.0 : 0.0) - a);
  }
  auto& s = stats_[size_t(SpecSource::Lookup)];
  ++s.rounds;
  s.drafts_offered += uint64_t(offered);
  s.drafts_accepted += uint64_t(accepted);
}

void SpeculationController::record_plain_round() {
  if (!block_drafts_) age_mtp(0);
  ++stats_[size_t(SpecSource::None)].rounds;
}

double SpeculationController::tokens_per_round() const {
  uint64_t rounds = 0, tokens = 0;
  for (const auto& s : stats_) {
    rounds += s.rounds;
    tokens += s.rounds + s.drafts_accepted;
  }
  return rounds ? double(tokens) / double(rounds) : 0.0;
}

}  // namespace qwengine::engine
