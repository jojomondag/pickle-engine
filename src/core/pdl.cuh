// Modified for qwengine from cinference:src/core/pdl.cuh @ 383e5db. See NOTICE.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <utility>

namespace qwengine::pdl {

// PickleEngine: PICKLE_PDL=0 launches every PDL kernel as an ordinary launch (A/B switch; the device-side
// trigger/wait are no-ops then). TensorFold measured PDL on 5090 GEMV chains 1.3-12% slower.
inline int pdl_allowed() {
    static const int on = [] { const char* e = std::getenv("PICKLE_PDL"); return (e && e[0] == '0') ? 0 : 1; }();
    return on;
}

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream            = nullptr;
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream. Every consumer control path that reads producer output must first call
// wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = pdl_allowed();

    cudaLaunchConfig_t config{};
    config.gridDim          = launch.grid;
    config.blockDim         = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream           = launch.stream;
    config.attrs            = &attribute;
    config.numAttrs         = 1;

    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but
// does not make producer writes visible to the consumer.
__device__ __forceinline__ void trigger_dependents() { cudaTriggerProgrammaticLaunchCompletion(); }

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() { cudaGridDependencySynchronize(); }

} // namespace qwengine::pdl
