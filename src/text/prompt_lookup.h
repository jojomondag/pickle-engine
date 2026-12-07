// Modified for qwengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.h @ 383e5db. See NOTICE.
#pragma once

#include "qwengine/types.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace qwengine::text {

// Prompt-lookup proposals for DFlash2 verify trees. A proposal continues the context (whose last
// token is the round's anchor) with the tokens that followed the most recent earlier occurrence of
// its longest indexed suffix window (8, 4 or 2 tokens). Each window length keeps its own estimate
// of the probability that a proposed token is committed given that the previous one was, learned
// from how far earlier proposals matched the committed tokens; a suffix that matches its earlier
// occurrence well beyond the longest window raises the estimate of that proposal.
class PromptLookup {
public:
    static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};

    // Writes up to out.size() tokens and returns how many. The context is indexed incrementally;
    // one that no longer extends the indexed tokens is indexed again from the start.
    std::uint32_t propose(std::span<const TokenId> context, std::span<TokenId> out);

    // Proposal for the continuation of context ++ extra (extra: speculative tokens not committed),
    // matched against the tokens already indexed by propose(context) (call that first, this
    // round). Changes no state: no indexing, the last proposal and the estimates stay as they
    // are. Writes up to out.size() tokens, returns how many; *log_p = per-token log-probability.
    std::uint32_t propose_tail(std::span<const TokenId> context, std::span<const TokenId> extra,
                               std::span<TokenId> out, float* log_p) const;

    // PICKLE_LOOKUP_KEY=1 (else the same as propose): every indexed window also links to the previous
    // occurrence of its hash, and the proposal is chosen among up to kKeyCandidates occurrences per
    // window (8, 4, 2): the continuation agreeing longest with `hint` (the round's DFlash block), ties
    // to the longer backward match, then the most recent. Lossless: the target verifies every token.
    std::uint32_t propose_hint(std::span<const TokenId> context, std::span<const TokenId> hint,
                               std::span<TokenId> out);
    static constexpr int kKeyCandidates = 16;
    // Tokens of the context suffix equal to the last proposal's occurrence (0 when none).
    [[nodiscard]] std::size_t match_length() const noexcept {
        return proposal_window_ >= 0 ? proposal_match_ : 0;
    }
    [[nodiscard]] static int key_mode() noexcept;

    // Scores the last proposal against the round's committed tokens.
    void observe(std::span<const TokenId> committed);

    // Log-probability of each token of the last proposal (0 when there is none).
    [[nodiscard]] float log_probability() const noexcept;

    // Whether the last proposal is trusted enough to be verified alone, without drafting: its
    // per-token estimate is at least kConfident (0.97 is the estimate's ceiling).
    [[nodiscard]] bool confident() const noexcept;
    static constexpr float kConfident = 0.96F;

private:
    // Open-addressed map from a window's 64-bit hash to its latest end position.
    struct WindowTable {
        std::vector<std::uint64_t> keys;
        std::vector<std::uint32_t> ends; // end position + 1; 0 marks an empty slot
        std::size_t size = 0;

        // Returns the previous end + 1 stored under the key (0 when new).
        std::uint32_t insert(std::uint64_t key, std::uint32_t end);
        [[nodiscard]] std::uint32_t find(std::uint64_t key) const noexcept;
        void clear() noexcept;
    };

    struct Estimate {
        double hits   = 0.0;
        double misses = 0.0;
    };

    void index_until(std::span<const TokenId> context, std::size_t end);

    std::array<WindowTable, kWindows.size()> tables_;
    // PICKLE_LOOKUP_KEY: prev_[w][end] = previous end + 1 of the same window hash (0 = none).
    std::array<std::vector<std::uint32_t>, kWindows.size()> prev_;
    std::array<Estimate, kWindows.size()> estimates_;
    // PICKLE_LOOKUP_CAL=1: per-token acceptance by match-length bucket (match < 4, < 8, < 16,
    // < 32, >= 32 tokens), counted over every observed proposal and kept across requests and
    // re-indexing (the per-window estimates above restart at a 0.25 prior with every request,
    // which at depth, where a turn is ~20 rounds, keeps them far below the real acceptance).
    static constexpr int kMatchBuckets = 5;
    std::array<Estimate, kMatchBuckets> match_est_{};
    static int match_bucket(std::size_t match) noexcept;
    [[nodiscard]] double probability_for(int window, std::size_t match) const noexcept;
    std::size_t indexed_  = 0; // window end positions [0, indexed_) are in the tables
    TokenId indexed_last_ = 0;
    std::vector<TokenId> proposal_;
    int proposal_window_        = -1;
    std::size_t proposal_match_ = 0; // tokens of the context suffix equal to the occurrence's
};

} // namespace qwengine::text
