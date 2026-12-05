// GPU kernel test for the GDN prefill recurrence: the tensor-core scan (default) against the FP32
// SIMT scan (PICKLE_GDN_SCAN=fp32) on identical inputs. Compares the BF16 core output and the FP32
// state after the chunked path; the recurrent tail is the same kernel in both paths.
#include "core/arena.h"
#include "core/device.h"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

// One (T, seed) case: run the TC scan and the FP32 scan on identical inputs, compare core and state.
void test_gdn_prefill_parity(std::int32_t T, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const std::size_t conv_bytes  = std::size_t(T) * gdn_dims::kConvChannels * sizeof(__nv_bfloat16);
    const std::size_t gate_bytes  = std::size_t(T) * gdn_dims::kValueHeads * sizeof(float);
    const std::size_t state_elems = std::size_t(gdn_dims::kValueHeads) * gdn_dims::kHeadDim *
                                    gdn_dims::kHeadDim;
    const std::size_t state_bytes = state_elems * sizeof(float);
    const std::size_t core_bytes  = std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16);

    std::vector<__nv_bfloat16> h_conv(std::size_t(T) * gdn_dims::kConvChannels);
    std::vector<float> h_g(std::size_t(T) * gdn_dims::kValueHeads);
    std::vector<float> h_beta(h_g.size());
    std::vector<float> h_state(state_elems);
    for (auto& x : h_conv) x = __float2bfloat16(fdist(rng));
    for (auto& x : h_g) x = -0.15f * fdist(rng);  // small negative gates, exp(g) in [0.74, 1]
    for (auto& x : h_beta) x = 0.5f + 0.5f * fdist(rng);
    for (auto& x : h_state) x = 0.5f * fdist(rng);

    DeviceBuffer d_conv(conv_bytes), d_g(gate_bytes), d_beta(gate_bytes);
    DeviceBuffer d_state_tc(state_bytes), d_state_fp(state_bytes);
    DeviceBuffer d_core_tc(core_bytes), d_core_fp(core_bytes);
    DeviceBuffer d_ws_tc(gdn_prefill_workspace_bytes(T)), d_ws_fp(gdn_prefill_workspace_bytes(T));
    d_conv.copy_from_host(h_conv.data(), conv_bytes);
    d_g.copy_from_host(h_g.data(), gate_bytes);
    d_beta.copy_from_host(h_beta.data(), gate_bytes);
    d_state_tc.copy_from_host(h_state.data(), state_bytes);
    d_state_fp.copy_from_host(h_state.data(), state_bytes);

    const __nv_bfloat16* conv = static_cast<const __nv_bfloat16*>(d_conv.p);
    const float* g             = static_cast<const float*>(d_g.p);
    const float* beta          = static_cast<const float*>(d_beta.p);

    gdn_prefill_ex(conv, g, beta, static_cast<const float*>(d_state_tc.p),
                   static_cast<float*>(d_state_tc.p), static_cast<__nv_bfloat16*>(d_core_tc.p), T,
                   d_ws_tc.p, d_ws_tc.bytes, 0, /*fp32_scan=*/false);
    gdn_prefill_ex(conv, g, beta, static_cast<const float*>(d_state_fp.p),
                   static_cast<float*>(d_state_fp.p), static_cast<__nv_bfloat16*>(d_core_fp.p), T,
                   d_ws_fp.p, d_ws_fp.bytes, 0, /*fp32_scan=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_core_tc(std::size_t(T) * gdn_dims::kValueDim);
    std::vector<__nv_bfloat16> h_core_fp(h_core_tc.size());
    std::vector<float> h_st_tc(state_elems), h_st_fp(state_elems);
    d_core_tc.copy_to_host(h_core_tc.data(), core_bytes);
    d_core_fp.copy_to_host(h_core_fp.data(), core_bytes);
    d_state_tc.copy_to_host(h_st_tc.data(), state_bytes);
    d_state_fp.copy_to_host(h_st_fp.data(), state_bytes);

    double core_err = 0.0, core_ref = 0.0, st_err = 0.0, st_ref = 0.0;
    for (std::size_t i = 0; i < h_core_tc.size(); ++i) {
        const double a = bf16_to_f64(h_core_tc[i]), b = bf16_to_f64(h_core_fp[i]);
        core_err += (a - b) * (a - b);
        core_ref += b * b;
    }
    for (std::size_t i = 0; i < state_elems; ++i) {
        const double a = h_st_tc[i], b = h_st_fp[i];
        st_err += (a - b) * (a - b);
        st_ref += b * b;
    }
    const double core_rmse = std::sqrt(core_err / core_ref);
    const double st_rmse   = std::sqrt(st_err / st_ref);
    std::cout << "T=" << T << " seed=" << seed << "  core rel RMSE " << core_rmse
              << "  state rel RMSE " << st_rmse << "\n";
    if (getenv("GDN_DEBUG")) {
        for (int tk = 0; tk < 4 && tk < T; ++tk)
            for (int v = 0; v < 4; ++v)
                std::cout << "  core[" << tk << "][" << v << "] tc=" << bf16_to_f64(h_core_tc[tk * gdn_dims::kValueDim + v])
                          << " fp=" << bf16_to_f64(h_core_fp[tk * gdn_dims::kValueDim + v]) << "\n";
    }
    require(core_rmse < 5e-2, "GDN prefill: TC vs FP32 core relative RMSE too large");
    require(st_rmse < 1e-2, "GDN prefill: TC vs FP32 state relative RMSE too large");
}

} // namespace

int main() {
    std::cout << "[test_gdn]\n";
    test_gdn_prefill_parity(128, 42);
    test_gdn_prefill_parity(256, 7);
    std::cout << "PASS\n";
    return 0;
}
