// Modified for qwengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.cpp @ 383e5db. See NOTICE.
#include "text/prompt_lookup.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace qwengine::text {
namespace {

// Per observed round, older evidence decays so the estimate follows the output's current mode
// (free reasoning text vs. copied code).
constexpr double kDecay       = 0.9;
constexpr double kPriorHits   = 1.0;
constexpr double kPriorMisses = 3.0;
constexpr double kMinimum     = 0.01;
constexpr double kMaximum     = 0.97;
// A proposal whose context suffix matches its earlier occurrence beyond the longest window is
// likely copied text: each further matched token counts as kMatchWeight prior hits, up to
// kMatchLimit matched tokens, so a long match is trusted from its first round.
constexpr std::size_t kMatchFloor = 8;
constexpr std::size_t kMatchLimit = 128;
constexpr double kMatchWeight     = 1.0;
// PICKLE_LOOKUP_CAL: priors per match bucket (per-token acceptance measured on synthetic agent
// turns at 70K depth: 0.66, 0.72, 0.87, 0.85; the last bucket assumed 0.9), worth kCalPrior
// observed tokens; counts decay by kCalDecay per observation of their bucket.
constexpr std::array<double, 5> kCalPriorP{0.65, 0.72, 0.85, 0.85, 0.90};
// PICKLE_LOOKUP_CAL_PRIOR / PICKLE_LOOKUP_CAL_DECAY override the two (A/B of how fast it follows).
double cal_env(const char* name, double fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::atof(v) : fallback;
}
const double kCalPrior = cal_env("PICKLE_LOOKUP_CAL_PRIOR", 8.0);
const double kCalDecay = cal_env("PICKLE_LOOKUP_CAL_DECAY", 0.995);

// PICKLE_LOOKUP_CAL: 1 = per-match-length counts (below); 2 = the per-window estimates as they
// are, but no longer reset when a new request re-indexes the context.
int lookup_cal_mode() {
    static const int mode = [] {
        const char* v = std::getenv("PICKLE_LOOKUP_CAL");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return mode;
}
bool lookup_cal_enabled() { return lookup_cal_mode() == 1; }

std::uint64_t window_hash(const TokenId* tokens, std::uint32_t length) {
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL ^ length;
    for (std::uint32_t i = 0; i < length; ++i) {
        hash ^= static_cast<std::uint32_t>(tokens[i]);
        hash *= 0xff51afd7ed558ccdULL;
        hash ^= hash >> 32;
    }
    return hash;
}

} // namespace

int PromptLookup::key_mode() noexcept {
    static const int mode = [] {
        const char* v = std::getenv("PICKLE_LOOKUP_KEY");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return mode;
}

std::uint32_t PromptLookup::WindowTable::insert(std::uint64_t key, std::uint32_t end) {
    if ((size + 1) * 2 > keys.size()) {
        std::vector<std::uint64_t> old_keys = std::move(keys);
        std::vector<std::uint32_t> old_ends = std::move(ends);
        const std::size_t capacity          = std::max<std::size_t>(4096, old_keys.size() * 2);
        keys.assign(capacity, 0);
        ends.assign(capacity, 0);
        size = 0;
        for (std::size_t slot = 0; slot < old_keys.size(); ++slot) {
            if (old_ends[slot] != 0) { (void)insert(old_keys[slot], old_ends[slot] - 1); }
        }
    }
    const std::size_t mask = keys.size() - 1;
    for (std::size_t slot = key & mask;; slot = (slot + 1) & mask) {
        if (ends[slot] == 0) {
            keys[slot] = key;
            ends[slot] = end + 1;
            ++size;
            return 0;
        }
        if (keys[slot] == key) {
            const std::uint32_t old = ends[slot];
            ends[slot]              = end + 1;
            return old;
        }
    }
}

std::uint32_t PromptLookup::WindowTable::find(std::uint64_t key) const noexcept {
    if (keys.empty()) { return 0; }
    const std::size_t mask = keys.size() - 1;
    for (std::size_t slot = key & mask;; slot = (slot + 1) & mask) {
        if (ends[slot] == 0) { return 0; }
        if (keys[slot] == key) { return ends[slot]; }
    }
}

void PromptLookup::WindowTable::clear() noexcept {
    std::fill(keys.begin(), keys.end(), 0);
    std::fill(ends.begin(), ends.end(), 0);
    size = 0;
}

void PromptLookup::index_until(std::span<const TokenId> context, std::size_t end) {
    const bool chain = key_mode() != 0;
    if (chain && end > indexed_) {
        for (auto& p : prev_) p.resize(end, 0);
    }
    for (std::size_t position = indexed_; position < end; ++position) {
        for (std::size_t window = 0; window < kWindows.size(); ++window) {
            const std::uint32_t length = kWindows[window];
            if (position + 1 < length) { continue; }
            const std::uint32_t old =
                tables_[window].insert(window_hash(context.data() + position + 1 - length, length),
                                       static_cast<std::uint32_t>(position));
            if (chain) prev_[window][position] = old;
        }
    }
    if (end > indexed_) {
        indexed_      = end;
        indexed_last_ = context[end - 1];
    }
}

std::uint32_t PromptLookup::propose(std::span<const TokenId> context, std::span<TokenId> out) {
    proposal_.clear();
    proposal_window_         = -1;
    const std::size_t length = context.size();
    if (indexed_ > length || (indexed_ != 0 && context[indexed_ - 1] != indexed_last_)) {
        for (WindowTable& table : tables_) { table.clear(); }
        for (auto& p : prev_) p.clear();
        if (lookup_cal_mode() != 2) { estimates_ = {}; }
        indexed_   = 0;
    }
    // Windows ending before the anchor, so a match is an earlier occurrence of the suffix.
    if (length < 2 || out.empty()) { return 0; }
    index_until(context, length - 1);
    for (std::size_t window = 0; window < kWindows.size(); ++window) {
        const std::uint32_t size = kWindows[window];
        if (length < size + 1) { continue; }
        const TokenId* suffix    = context.data() + length - size;
        const std::uint32_t end1 = tables_[window].find(window_hash(suffix, size));
        if (end1 == 0) { continue; }
        const std::size_t end = end1 - 1;
        if (!std::equal(suffix, suffix + size, context.data() + end + 1 - size)) { continue; }
        std::size_t match = size;
        while (match < kMatchLimit && match <= end &&
               context[end - match] == context[length - 1 - match]) {
            ++match;
        }
        // The continuation after the occurrence; past the anchor it repeats with the period.
        const std::size_t period = length - 1 - end;
        for (std::size_t j = 0; j < out.size(); ++j) {
            const std::size_t source = end + 1 + j;
            out[j]                   = source < length ? context[source] : out[j - period];
        }
        proposal_.assign(out.begin(), out.end());
        proposal_window_ = static_cast<int>(window);
        proposal_match_  = match;
        return static_cast<std::uint32_t>(out.size());
    }
    return 0;
}

std::uint32_t PromptLookup::propose_hint(std::span<const TokenId> context,
                                         std::span<const TokenId> hint, std::span<TokenId> out) {
    if (key_mode() == 0 || hint.empty()) { return propose(context, out); }
    // propose() resets/indexes and finds the engine's own choice (most recent occurrence of the
    // longest window); then the candidates are scanned and the best by agreement replaces it.
    const std::uint32_t n0 = propose(context, out);
    if (n0 == 0) { return 0; }
    const std::size_t length = context.size();
    std::size_t best_end = 0, best_match = 0, best_agree = 0;
    int best_window = -1;
    for (std::size_t window = 0; window < kWindows.size(); ++window) {
        const std::uint32_t size = kWindows[window];
        if (length < size + 1) { continue; }
        const TokenId* suffix = context.data() + length - size;
        std::uint32_t end1    = tables_[window].find(window_hash(suffix, size));
        for (int c = 0; c < kKeyCandidates && end1 != 0; ++c) {
            const std::size_t end = end1 - 1;
            end1                  = end < prev_[window].size() ? prev_[window][end] : 0;
            if (!std::equal(suffix, suffix + size, context.data() + end + 1 - size)) { continue; }
            std::size_t agree = 0;
            while (agree < hint.size() && end + 1 + agree < length &&
                   context[end + 1 + agree] == hint[agree]) {
                ++agree;
            }
            std::size_t match = size;
            while (match < kMatchLimit && match <= end &&
                   context[end - match] == context[length - 1 - match]) {
                ++match;
            }
            if (best_window < 0 || agree > best_agree ||
                (agree == best_agree && match > best_match)) {
                best_end = end, best_match = match, best_agree = agree;
                best_window = static_cast<int>(window);
            }
        }
    }
    if (best_window < 0) { return n0; }
    const std::size_t period = length - 1 - best_end;
    for (std::size_t j = 0; j < out.size(); ++j) {
        const std::size_t source = best_end + 1 + j;
        out[j]                   = source < length ? context[source] : out[j - period];
    }
    proposal_.assign(out.begin(), out.end());
    proposal_window_ = best_window;
    proposal_match_  = best_match;
    return static_cast<std::uint32_t>(out.size());
}

int PromptLookup::match_bucket(std::size_t match) noexcept {
    return match < 4 ? 0 : match < 8 ? 1 : match < 16 ? 2 : match < 32 ? 3 : 4;
}

void PromptLookup::observe(std::span<const TokenId> committed) {
    if (proposal_window_ < 0) { return; }
    const std::size_t limit = std::min(proposal_.size(), committed.size());
    std::size_t hits        = 0;
    while (hits < limit && proposal_[hits] == committed[hits]) { ++hits; }
    if (lookup_cal_enabled()) {
        // Censored geometric count: hits per accepted token, a miss only when one was seen.
        Estimate& m = match_est_[std::size_t(match_bucket(proposal_match_))];
        m.hits      = kCalDecay * m.hits + static_cast<double>(hits);
        m.misses    = kCalDecay * m.misses + (hits < limit ? 1.0 : 0.0);
    }
    Estimate& estimate = estimates_[static_cast<std::size_t>(proposal_window_)];
    estimate.hits      = kDecay * estimate.hits + static_cast<double>(hits);
    estimate.misses    = kDecay * estimate.misses + (hits < limit ? 1.0 : 0.0);
    proposal_window_   = -1;
}

double PromptLookup::probability_for(int window, std::size_t match) const noexcept {
    if (lookup_cal_enabled()) {
        const int b        = match_bucket(match);
        const Estimate& m  = match_est_[std::size_t(b)];
        const double prior = kCalPriorP[std::size_t(b)];
        const double p     = (m.hits + kCalPrior * prior) /
                         (m.hits + m.misses + kCalPrior * prior + kCalPrior * (1.0 - prior));
        return std::clamp(p, kMinimum, kMaximum);
    }
    const Estimate& estimate = estimates_[static_cast<std::size_t>(window)];
    const double matched =
        kMatchWeight * static_cast<double>(match > kMatchFloor ? match - kMatchFloor : 0);
    const double probability =
        (estimate.hits + kPriorHits + matched) /
        (estimate.hits + estimate.misses + kPriorHits + kPriorMisses + matched);
    return std::clamp(probability, kMinimum, kMaximum);
}

float PromptLookup::log_probability() const noexcept {
    if (proposal_window_ < 0) { return 0.0F; }
    return static_cast<float>(std::log(probability_for(proposal_window_, proposal_match_)));
}

std::uint32_t PromptLookup::propose_tail(std::span<const TokenId> context,
                                         std::span<const TokenId> extra, std::span<TokenId> out,
                                         float* log_p) const {
    if (log_p) *log_p = 0.0F;
    const std::size_t n_ctx = context.size();
    const std::size_t total = n_ctx + extra.size();
    // Only valid on the index propose(context) left: windows ending before the context's last token.
    if (out.empty() || total < 3 || indexed_ + 1 != n_ctx) { return 0; }
    const auto at = [&](std::size_t i) { return i < n_ctx ? context[i] : extra[i - n_ctx]; };
    TokenId suffix[8];
    for (std::size_t window = 0; window < kWindows.size(); ++window) {
        const std::uint32_t size = kWindows[window];
        if (total < size + 1) { continue; }
        for (std::uint32_t i = 0; i < size; ++i) suffix[i] = at(total - size + i);
        const std::uint32_t end1 = tables_[window].find(window_hash(suffix, size));
        if (end1 == 0) { continue; }
        const std::size_t end = end1 - 1;  // < n_ctx - 1
        bool same = true;
        for (std::uint32_t i = 0; i < size && same; ++i) same = at(end + 1 - size + i) == suffix[i];
        if (!same) { continue; }
        std::size_t match = size;
        while (match < kMatchLimit && match <= end && at(end - match) == at(total - 1 - match)) {
            ++match;
        }
        const std::size_t period = total - 1 - end;
        for (std::size_t j = 0; j < out.size(); ++j) {
            const std::size_t source = end + 1 + j;
            out[j]                   = source < total ? at(source) : out[j - period];
        }
        if (log_p) *log_p = static_cast<float>(std::log(probability_for(int(window), match)));
        return static_cast<std::uint32_t>(out.size());
    }
    return 0;
}

bool PromptLookup::confident() const noexcept {
    return proposal_window_ >= 0 && log_probability() >= std::log(kConfident);
}

} // namespace qwengine::text
