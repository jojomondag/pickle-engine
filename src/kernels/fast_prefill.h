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
}  // namespace qwengine::kernels
