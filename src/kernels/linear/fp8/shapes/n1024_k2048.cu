// Shared-expert gate|up [1024,2048] with the SwiGLU pair epilogue -> h bf16 [T][512].
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"
#include "kernels/linear/fp8/shapes/shared_expert.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = shared_expert::UpGeometry;
constexpr auto kKind = LinearEpilogue::SwiGlu;
using Gemv = shared_expert::UpGemv;
using C2   = shared_expert::UpSimt<2>;
using C4   = shared_expert::UpSimt<4>;
using C5   = shared_expert::UpSimt<5>;
using C6   = shared_expert::UpSimt<6>;
using C7   = shared_expert::UpSimt<7>;
using C8   = shared_expert::UpSimt<8>;
using C16  = Fp8SimtSchedule<2, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::TokenTilesContiguous, 2, 1>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens == 5) return launch_fp8_simt<Geometry, kKind, 5, C5>;
    if (tokens == 6) return launch_fp8_simt<Geometry, kKind, 6, C6>;
    if (tokens == 7) return launch_fp8_simt<Geometry, kKind, 7, C7>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    return launch_fp8_simt<Geometry, kKind, 16, C16>;
}
} // namespace

const Fp8ShapeEntry kFp8N1024K2048{
    1024, 2048, kKind, launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8DefaultSchedule>,
    kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
