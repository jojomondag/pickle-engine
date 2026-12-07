#pragma once
// PickleEngine: the approximate fast prefill paths (NVFP4 x NVFP4 MoE, tensor-core GDN scan) run only for prefill
// chunks of at least this many tokens. Short prompts and short continuations keep the exact paths, whose numerics
// the DFlash2 drafter was tuned on (both fast paths alone cost 4-10% decode speed through lower acceptance:
// PROGRESS iterations 6 and 8). PICKLE_FAST_PREFILL_MIN=<tokens>, default 2048; 0 = always fast, -1 = never.
#include <cstdint>
#include <cstdlib>

namespace qwengine::kernels {
inline bool fast_prefill(std::int32_t tokens) {
    static const long min_tokens = [] {
        const char* e = std::getenv("PICKLE_FAST_PREFILL_MIN");
        return (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 2048L;
    }();
    return min_tokens >= 0 && tokens >= min_tokens;
}
// PICKLE_SMALL_PREFILL (default ON since iter32-defaults; =0 disables): turns on the small-prefill-chunk launch choices together
// (PICKLE_SPLITK_MAX=2048, PICKLE_ATTN_SPLIT_MAX=64 unless those are set themselves): deltas of a
// warm turn at depth (16 < T < 2048) stop paying for GEMM/attention grids sized for 4K chunks.
inline bool small_prefill() {
    static const bool on = [] {
        const char* e = std::getenv("PICKLE_SMALL_PREFILL");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return on;
}
}  // namespace qwengine::kernels
