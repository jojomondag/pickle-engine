#pragma once

// Per-column sequence-repeat (DRY) penalties for the sampler; plain host/device data, no CUDA.
// The host computes them (engine/dry_penalty.h) for the thinking span of a sampling request and
// uploads one entry per verify column; the sampled finalize kernels subtract them from the
// top-20 candidates before the truncated distribution is formed (kernels/head/head.h).

#include <cstdint>

namespace qwengine::kernels {

inline constexpr int kDryMaxEntries = 8;   // penalized tokens per column
inline constexpr int kDryMaxColumns = 16;  // = kSamplerMaxColumns

struct DryColumn {
    std::int32_t n = 0;                      // live entries (0 = no penalty)
    std::int32_t ids[kDryMaxEntries] = {};   // token ids
    float penalty[kDryMaxEntries]    = {};   // logit to subtract (> 0)
};

} // namespace qwengine::kernels
