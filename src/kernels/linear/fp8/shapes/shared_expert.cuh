// Shared-expert decode schedules, one definition for the standalone launches (n1024_k2048.cu,
// n2048_k512.cu) and for the copy folded into the decode MoE launches (moe_decode.cu,
// PICKLE_MOE_SHARED_FOLD). Both must use the same schedule or the fold is no longer bit-exact.
#pragma once

#include "kernels/linear/fp8/fp8_config.h"

namespace qwengine::kernels::detail::shared_expert {

// gate|up [1024,2048] with the SwiGLU pair epilogue -> h bf16 [T][512].
using UpGeometry = Fp8Geometry<1024, 2048>;
using UpGemv = Fp8GemvSchedule<2, 2, 16, 1, Fp8CodeCache::Default, 2, 4, 1>;
template <int Tile>
using UpSimt = Fp8SimtSchedule<2, 2, 16, Tile, 1, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;

// down [2048,512] scaled by sigmoid(shared gate logit) -> FP32. K = 512 = 4 phases of 128
// (4 values per lane, identical FP32 K-order to baseline); 2 row warps x 2 rows = 512 CTAs.
using DownGeometry = Fp8Geometry<2048, 512>;
using DownGemv = Fp8GemvSchedule<2, 2, 4, 1, Fp8CodeCache::Default, 4, 4, 1>;
template <int Tile>
using DownSimt = Fp8SimtSchedule<2, 2, 4, Tile, 1, Fp8SimtActivationAccess::TokenPacked,
                                 Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;

} // namespace qwengine::kernels::detail::shared_expert
