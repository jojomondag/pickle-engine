#pragma once

// Sequence-repeat ("DRY") penalty for the thinking span (pure host logic, sampler rung r1).
//
// For the next token after a context it finds the earlier places, inside the thinking span and
// the last `window` tokens, where the context's last token occurred, and how far each match
// extends backwards (m tokens, the last token included, at most max_match). The token that
// followed such a place would repeat the matched sequence. A token t is penalized when its
// longest match m_t >= allowed and at least min_count of its matches are >= allowed:
//
//   penalty(t) = min(cap, multiplier * base^(m_t - allowed + count_t - min_count))
//
// min_count = 1 is the classic DRY (Weidmann, oobabooga #5677); a larger min_count waits until a
// sequence has been repeated several times, which is what a thinking loop does and a re-quoted
// identifier mostly does not. Defaults were picked on the recorded corpus (bench/dry_corpus.py).
//
// Off by default. PICKLE_DRY_THINKING=1 turns it on for sampling requests (temperature > 0)
// while the model is thinking; greedy requests and the answer are never touched.
// PICKLE_DRY="allowed,min_count,window,multiplier,base,cap" overrides the parameters.

#include "kernels/head/dry_column.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace qwengine::engine {

struct DryParams {
    bool enabled      = false;
    int allowed       = 8;
    int min_count     = 2;
    int window        = 512;
    int max_match     = 64;
    float multiplier  = 0.8f;
    float base        = 1.75f;
    float cap         = 8.0f;
};

// The process-wide parameters from the environment (read once).
[[nodiscard]] const DryParams& dry_params();
[[nodiscard]] DryParams parse_dry_params(const char* enabled, const char* overrides);

// Penalties for the token that follows the context seq[0..) ++ tail[0..), matching only at
// positions >= begin (the start of the thinking span, an index into seq). Keeps the
// kDryMaxEntries largest. Returns out.n.
int dry_column(std::span<const std::int32_t> seq, std::span<const std::int32_t> tail,
               std::size_t begin, const DryParams& params, kernels::DryColumn& out);

} // namespace qwengine::engine
