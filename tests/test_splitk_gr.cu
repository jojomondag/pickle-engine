// GR down [256, 8192] SiluQuarter linear at small-prefill widths versus an FP64 host reference.
// Run with PICKLE_SPLITK_MAX=0 and =2048 to compare the tiled and split-K A16 paths.
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace qwengine::kernels;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

int main(int argc, char** argv) {
    constexpr int N = 256, K = 8192, kMaxT = 2048;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::uint8_t> codes(std::size_t(N) * K);
    std::vector<float> wf(codes.size());
    for (std::size_t i = 0; i < codes.size(); ++i) {
        __nv_fp8_e4m3 c(nd(rng) * 0.5f);
        codes[i] = c.__x;
        wf[i] = float(c);
    }
    std::vector<__nv_bfloat16> scales(N);
    std::vector<float> sf(N);
    for (int i = 0; i < N; ++i) { scales[i] = __float2bfloat16(0.02f + 0.01f * (i % 7)); sf[i] = __bfloat162float(scales[i]); }
    std::vector<__nv_bfloat16> x(std::size_t(kMaxT) * K);
    std::vector<float> xf(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = __float2bfloat16(nd(rng)); xf[i] = __bfloat162float(x[i]); }

    std::uint8_t* d_codes; __nv_bfloat16 *d_scales, *d_x, *d_out; void* d_ws;
    const std::size_t ws_bytes = std::size_t(256) << 20;
    CK(cudaMalloc(&d_codes, codes.size())); CK(cudaMalloc(&d_scales, N * 2));
    CK(cudaMalloc(&d_x, x.size() * 2)); CK(cudaMalloc(&d_out, std::size_t(kMaxT) * N * 2));
    CK(cudaMalloc(&d_ws, ws_bytes));
    CK(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scales, scales.data(), N * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    const Fp8RowWeight w{d_codes, d_scales, N, K};
    const int Ts[] = {17, 24, 31, 32, 33, 48, 64, 65, 100, 128, 200, 256, 257, 400, 511, 512, 800, 1024, 1600, 2048};
    for (int T : Ts) {
        CK(cudaMemset(d_out, 0xFF, std::size_t(kMaxT) * N * 2));
        linear_fp8(d_x, T, w, linear_silu_quarter(d_out), d_ws, ws_bytes, nullptr, Fp8LinearPath::A16);
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> out(std::size_t(T) * N);
        CK(cudaMemcpy(out.data(), d_out, out.size() * 2, cudaMemcpyDeviceToHost));
        double max_err = 0, sum_err = 0; int bad = 0, worst_t = -1, worst_r = -1;
        for (int t = 0; t < T; t += (T > 256 ? 7 : 1)) {
            for (int r = 0; r < N; ++r) {
                double acc = 0;
                const float* xr = &xf[std::size_t(t) * K];
                const float* wr = &wf[std::size_t(r) * K];
                for (int k = 0; k < K; ++k) acc += double(xr[k]) * wr[k];
                const double v = acc * sf[r] * 0.25;
                const double ref = v / (1.0 + std::exp(-v));
                const double got = __bfloat162float(out[std::size_t(t) * N + r]);
                const double err = std::fabs(got - ref) / (std::fabs(ref) + 0.05);
                sum_err += err;
                if (!(err < 0.02)) ++bad;
                if (!(err <= max_err)) { max_err = err; worst_t = t; worst_r = r; }
            }
        }
        std::printf("T=%5d max_rel_err %.4g (t=%d r=%d) bad %d\n", T, max_err, worst_t, worst_r, bad);
    }
    // Wide BF16 stores (shape bit 4, T <= 64) and GR write (shape bit 2, T <= 256).
    struct Case { int n, k; bool grw; int maxT; };
    const Case cases[] = {{12288, 2048, false, 64}, {9216, 2048, false, 64}, {8192, 2048, false, 64},
                          {2048, 4096, true, 256}};
    for (const Case& c : cases) {
        std::vector<std::uint8_t> cc(std::size_t(c.n) * c.k);
        std::vector<float> cw(cc.size());
        for (std::size_t i = 0; i < cc.size(); ++i) { __nv_fp8_e4m3 q(nd(rng) * 0.5f); cc[i] = q.__x; cw[i] = float(q); }
        std::vector<__nv_bfloat16> cs(c.n); std::vector<float> csf(c.n);
        for (int i = 0; i < c.n; ++i) { cs[i] = __float2bfloat16(0.02f + 0.01f * (i % 5)); csf[i] = __bfloat162float(cs[i]); }
        std::uint8_t* dc; __nv_bfloat16* dsc; float *dX, *dinj;
        CK(cudaMalloc(&dc, cc.size())); CK(cudaMalloc(&dsc, c.n * 2));
        CK(cudaMemcpy(dc, cc.data(), cc.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, cs.data(), c.n * 2, cudaMemcpyHostToDevice));
        const std::size_t outn = std::size_t(c.maxT) * (c.grw ? 4 * c.n : c.n);
        CK(cudaMalloc(&dX, outn * 4)); CK(cudaMalloc(&dinj, std::size_t(c.maxT) * 16));
        std::vector<float> inj(std::size_t(c.maxT) * 4), X0(outn);
        for (auto& v : inj) v = nd(rng);
        for (auto& v : X0) v = nd(rng);
        CK(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice));
        const Fp8RowWeight cwt{dc, dsc, c.n, c.k};
        for (int T : {17, 24, 32, 33, 48, 64, 65, 100, 128, 200, 256}) {
            if (T > c.maxT) break;
            CK(cudaMemcpy(dX, X0.data(), outn * 4, cudaMemcpyHostToDevice));
            const LinearEpilogueParams ep = c.grw ? linear_gr_write(dX, dinj)
                                                  : linear_store_bf16(reinterpret_cast<__nv_bfloat16*>(dX));
            linear_fp8(d_x, T, cwt, ep, d_ws, ws_bytes, nullptr, Fp8LinearPath::A16);
            CK(cudaDeviceSynchronize());
            std::vector<float> got(outn);
            CK(cudaMemcpy(got.data(), dX, outn * 4, cudaMemcpyDeviceToHost));
            double max_err = 0; int bad = 0;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < c.n; r += 3) {
                    double acc = 0;
                    for (int k = 0; k < c.k; ++k) acc += double(xf[std::size_t(t) * c.k + k]) * cw[std::size_t(r) * c.k + k];
                    const double v = acc * csf[r];
                    if (c.grw) {
                        for (int s4 = 0; s4 < 4; ++s4) {
                            const std::size_t o = (std::size_t(t) * 4 + s4) * c.n + r;
                            const double ref = X0[o] + double(inj[t * 4 + s4]) * v;
                            const double err = std::fabs(got[o] - ref) / (std::fabs(ref) + 0.05);
                            if (!(err < 1e-3)) ++bad;
                            if (!(err <= max_err)) max_err = err;
                        }
                    } else {
                        const double g = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(got.data())[std::size_t(t) * c.n + r]);
                        const double err = std::fabs(g - v) / (std::fabs(v) + 0.05);
                        if (!(err < 0.02)) ++bad;
                        if (!(err <= max_err)) max_err = err;
                    }
                }
            }
            std::printf("N=%d K=%d %s T=%4d max_rel_err %.4g bad %d\n", c.n, c.k, c.grw ? "GrWrite" : "StoreBf16", T, max_err, bad);
        }
        cudaFree(dc); cudaFree(dsc); cudaFree(dX); cudaFree(dinj);
    }
    return 0;
}
