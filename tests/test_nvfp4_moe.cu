// GPU kernel tests for NVFP4 MoE (decode/verify + prefill + separate gate/up factors) and
// startup FP8-row / NVFP4 expert quantization against FP64 CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/fast_prefill.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kTopK = dims::kTopK;         // 8
constexpr int kRld  = dims::kRouterRows;   // 257
constexpr int MAXM_T = dims::kMaxStepTokens;  // 8

double e2m1_decode(uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xF];
}

double e4m3_decode(uint8_t byte) {
    __nv_fp8_e4m3 v;
    v.__x = byte;
    return double(float(v));
}

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// Nearest E2M1 (NVFP4) level over {0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to even code, saturating at 6.
double e2m1_round(double x) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double a = std::fabs(x);
    if (!(a <= kMag[7])) return std::copysign(kMag[7], x);  // > 6 (and NaN) saturates
    int best     = 0;
    double bestd = std::fabs(a - kMag[0]);
    for (int m = 1; m < 8; ++m) {
        const double d = std::fabs(a - kMag[m]);
        if (d < bestd || (d == bestd && (m & 1) == 0)) {  // tie -> even code (ties to even)
            bestd = d;
            best  = m;
        }
    }
    return std::copysign(kMag[best], x);
}

// NVFP4 activation quantization of one row, mirroring fp4_quantize_kernel in moe_prefill.cu:
//   g = amax / (6 * 448);  per 16-value block  sb = e4m3(block_amax / g / 6);
//   value = e2m1(x / (e4m3(sb) * g)) * e4m3(sb) * g,  inv = 1 / (e4m3(sb) * g).
std::vector<double> nvfp4_quantize_row(const std::vector<double>& row) {
    const int K = static_cast<int>(row.size());
    float amax = 0.0f;
    for (double v : row) amax = std::max(amax, std::fabs(float(v)));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g     = std::isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    std::vector<double> q(row.size());
    for (int blk = 0; blk < K / 16; ++blk) {
        float bm = 0.0f;
        for (int j = 0; j < 16; ++j) bm = std::max(bm, std::fabs(float(row[blk * 16 + j])));
        __nv_fp8_e4m3 sbv(bm * inv_g * (1.0f / 6.0f));  // satfinite, round to nearest even
        const double sd_g = e4m3_decode(sbv.__x) * double(g);
        const double inv  = sd_g > 0.0 ? 1.0 / sd_g : 0.0;
        for (int j = 0; j < 16; ++j) q[blk * 16 + j] = e2m1_round(row[blk * 16 + j] * inv) * sd_g;
    }
    return q;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_nvfp4_moe_decode_and_prefill() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Keep E4M3 scales well-behaved positive finite values (exponent 4..9, mantissa 0..7).
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // Populate a subset of experts densely (all 256 allocated, router picks among 0..31 so CPU
    // oracle only needs to inspect active experts, keeping the test sub-second).
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0);
    std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0);
    std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

    constexpr int kActiveExperts = 24;
    for (int e = 0; e < kActiveExperts; ++e) {
        // Deliberately distinct gate vs up weight_scale_2 to verify row-parity factor selection!
        h_gfac[e] = 0.015f + 0.002f * float(e % 7);
        h_ufac[e] = 0.031f + 0.003f * float((e + 3) % 5);
        h_dfac[e] = 0.020f + 0.001f * float(e % 9);

        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 2); ++i) {
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 16); ++i) {
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 2); ++i) {
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 16); ++i) {
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    constexpr int kMaxT = 2048;  // covers the fast-prefill gate boundary (PICKLE_FAST_PREFILL_MIN)
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);
    int split_bad = 0;

    auto run_case = [&](int T, bool check_decode) {
        // What the kernel actually does for this chunk: FP4 needs an FP4 workspace AND
        // T >= PICKLE_FAST_PREFILL_MIN (default 2048); shorter chunks keep the exact path.
        const bool fp4_path = pre_ws.fp4 && fast_prefill(T);
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e) {
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws, nullptr);

        std::vector<float> h_X_pre(h_X0.size());
        CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // DIAG
        const bool diag = std::getenv("PICKLE_TEST_DIAG") != nullptr;
        const int pairs = T * kTopK;
        std::vector<__nv_bfloat16> h_act_gpu, h_down_gpu;
        std::vector<int> h_ptok, h_pidx, h_pdst;
        if (diag) {
            h_act_gpu.resize(std::size_t(pairs) * kI);
            h_down_gpu.resize(std::size_t(pairs) * kH);
            h_ptok.resize(pairs); h_pidx.resize(pairs); h_pdst.resize(pairs);
            CUDA_CHECK(cudaMemcpy(h_act_gpu.data(), pre_ws.act, h_act_gpu.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_down_gpu.data(), pre_ws.down, h_down_gpu.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ptok.data(), pre_ws.pair_token, pairs * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_pidx.data(), pre_ws.idx, pairs * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_pdst.data(), pre_ws.pair_dst, pairs * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<float> h_X_dec;
        if (check_decode) {
            CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts, nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act, false, nullptr);
            moe_down_combine_decode(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_dec.p),
                                    dec_ws.ypart, dec_ws.done, false, nullptr);
            h_X_dec.resize(h_X0.size());
            CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            // SPLIT parity: the G-CTA-per-tile split paths must be bit-identical (same per-slot
            // 4-cg part-sum order, same *wfactor, same TOPK fmaf chain).
            for (int g = 2; g <= 4; g += 2) {
                std::vector<float> h_X_split(h_X0.size());
                CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
                moe_down_combine_decode_split(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                              static_cast<const float*>(d_yshared.p),
                                              static_cast<const float*>(d_inj.p),
                                              static_cast<float*>(d_X_dec.p), dec_ws.ypart,
                                              dec_ws.done, g, false, nullptr);
                CUDA_CHECK(cudaMemcpy(h_X_split.data(), d_X_dec.p, h_X0.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaDeviceSynchronize());
                for (std::size_t i = 0; i < h_X_split.size(); ++i) {
                    if (h_X_split[i] != h_X_dec[i]) {
                        std::cerr << "  SPLIT MISMATCH g=" << g << " T=" << T << " at " << i << ": "
                                  << h_X_split[i] << " vs " << h_X_dec[i] << "\n";
                        ++split_bad;
                        break;
                    }
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU FP64 oracle for tokens 0 and T-1 (verifying exact routing + separate gate/up factors + SwiGLU + GR write).
        std::vector<int> check_tokens = {0};
        if (T > 1) check_tokens.push_back(T - 1);
        double max_rel_pre = 0.0, max_rel_dec = 0.0, max_rel_diff = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            // The FP4 prefill path (default) quantizes both activations to NVFP4 before the GEMMs:
            // x (K=2048) into the up projection and the SwiGLU output h (K=512) into the down
            // projection. The decode path keeps the exact bf16 values, so the oracle carries two
            // references: y_acc (quantized activations, prefill) and y_exact (decode).
            std::vector<double> xrow(kH);
            for (int j = 0; j < kH; ++j) xrow[j] = bf16_to_f64(h_x[std::size_t(t) * kH + j]);
            const std::vector<double> xq = nvfp4_quantize_row(xrow);

            std::vector<double> y_acc(kH, 0.0), y_exact(kH, 0.0);
            for (int h = 0; h < kH; ++h) {
                const double ys = double(h_yshared[std::size_t(t) * kH + h]);
                y_acc[h]   = ys;
                y_exact[h] = ys;
            }

            for (int k = 0; k < kTopK; ++k) {
                const int e = order[k];
                const double wk = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
                std::vector<double> act(kI), act_exact(kI);
                for (int i = 0; i < kI; ++i) {
                    double acc_g = 0.0, acc_u = 0.0;
                    double acc_gq = 0.0, acc_uq = 0.0;  // over the NVFP4-quantized x row
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            const double q0 = xq[blk * 16 + 2 * j];
                            const double q1 = xq[blk * 16 + 2 * j + 1];
                            const double dg0 = e2m1_decode(bg & 0xF), dg1 = e2m1_decode(bg >> 4);
                            const double du0 = e2m1_decode(bu & 0xF), du1 = e2m1_decode(bu >> 4);
                            acc_g += (dg0 * x0 + dg1 * x1) * sc_g;
                            acc_u += (du0 * x0 + du1 * x1) * sc_u;
                            acc_gq += (dg0 * q0 + dg1 * q1) * sc_g;
                            acc_uq += (du0 * q0 + du1 * q1) * sc_u;
                        }
                    }
                    // Act is rounded to BF16 between up and down projections.
                    act_exact[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                    act[i]       = bf16_to_f64(__float2bfloat16(float(silu(acc_gq) * acc_uq)));
                }
                const std::vector<double> act_q = nvfp4_quantize_row(act);
                std::vector<double> down_q(kH, 0.0), down_ex(kH, 0.0);
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc = 0.0, acc_ex = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (kI / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (kI / 16);
                    for (int blk = 0; blk < kI / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            const double d0 = e2m1_decode(b & 0xF), d1 = e2m1_decode(b >> 4);
                            const int c0 = blk * 16 + 2 * j, c1 = c0 + 1;
                            acc += (d0 * act_q[c0] + d1 * act_q[c1]) * sc;
                            acc_ex += (d0 * act_exact[c0] + d1 * act_exact[c1]) * sc;
                        }
                    }
                    y_acc[h] += wk * acc;
                    y_exact[h] += wk * acc_ex;
                    down_q[h] = acc;
                    down_ex[h] = acc_ex;
                }
                if (diag && t == 0 && k == 0) {
                    int pos = -1;
                    for (int p = 0; p < pairs; ++p)
                        if (h_ptok[p] == t && h_pidx[p] == e) pos = p;
                    double aq = 0, ax = 0, ar = 0, dq = 0, dx = 0, dr = 0;
                    for (int i = 0; i < kI; ++i) {
                        const double gv = bf16_to_f64(h_act_gpu[std::size_t(pos) * kI + i]);
                        aq += (gv - act[i]) * (gv - act[i]);
                        ax += (gv - act_exact[i]) * (gv - act_exact[i]);
                        ar += gv * gv;
                    }
                    for (int h = 0; h < kH; ++h) {
                        const double gv = bf16_to_f64(h_down_gpu[std::size_t(pos) * kH + h]);
                        dq += (gv - down_q[h]) * (gv - down_q[h]);
                        dx += (gv - down_ex[h]) * (gv - down_ex[h]);
                        dr += gv * gv;
                    }
                    std::cout << "  DIAG pos=" << pos;
                    for (int p = 0; p < pairs; ++p)
                        std::cout << " (" << h_ptok[p] << "," << h_pidx[p] << "->" << h_pdst[p] << ")";
                    std::cout << "\n  DIAG act gpu:";
                    for (int i = 0; i < 8; ++i)
                        std::cout << " " << bf16_to_f64(h_act_gpu[std::size_t(pos) * kI + i]);
                    std::cout << "\n  DIAG act q  :";
                    for (int i = 0; i < 8; ++i) std::cout << " " << act[i];
                    std::cout << "\n  DIAG act ex :";
                    for (int i = 0; i < 8; ++i) std::cout << " " << act_exact[i];
                    std::cout << "\n  DIAG down gpu:";
                    for (int h = 0; h < 4; ++h)
                        std::cout << " " << bf16_to_f64(h_down_gpu[std::size_t(pos) * kH + h]);
                    std::cout << "\n  DIAG down q  :";
                    for (int h = 0; h < 4; ++h) std::cout << " " << down_q[h];
                    std::cout << "\n";
                    std::cout << "  DIAG t=0 e=" << e << " act_q_rel=" << std::sqrt(aq / ar)
                              << " act_exact_rel=" << std::sqrt(ax / ar)
                              << " down_q_rel=" << std::sqrt(dq / dr)
                              << " down_exact_rel=" << std::sqrt(dx / dr) << "\n";
                }
            }

            double err_pre_sq = 0.0, err_dec_sq = 0.0, diff_sq = 0.0, ref_sq = 0.0,
                   ref_ex_sq = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                    // FP4 prefill quantizes activations -> compare against the quantized
                    // reference; the BF16 path keeps exact activations -> compare against the
                    // exact reference.
                    const double ref = double(h_X0[idx]) + inj_s * (fp4_path ? y_acc[h] : y_exact[h]);
                    const double ref_ex = double(h_X0[idx]) + inj_s * y_exact[h];
                    const double vp  = double(h_X_pre[idx]);
                    err_pre_sq += (vp - ref) * (vp - ref);
                    ref_sq     += ref * ref;
                    if (check_decode) {
                        const double vd = double(h_X_dec[idx]);
                        err_dec_sq += (vd - ref_ex) * (vd - ref_ex);
                        ref_ex_sq  += ref_ex * ref_ex;
                        diff_sq    += (vd - vp) * (vd - vp);
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre_sq / ref_sq));
            if (check_decode) {
                max_rel_dec  = std::max(max_rel_dec, std::sqrt(err_dec_sq / ref_ex_sq));
                max_rel_diff = std::max(max_rel_diff, std::sqrt(diff_sq / ref_sq));
            }
        }
        const char* path = fp4_path ? "fp4" : "bf16";
        std::cout << "  MoE T=" << T << " [" << path << "] prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) {
            std::cout << " decode_rel_rmse=" << max_rel_dec << " dec_vs_pre=" << max_rel_diff;
        }
        std::cout << "\n";
        // The FP4 path quantizes activations to NVFP4; on the test's white-noise inputs that
        // adds ~2-3% relative RMSE on top of the GEMM error (the oracle reproduces the
        // quantization, but not the hardware cvt.rn.satfinite.e2m1 tie-breaking exactly). The
        // BF16 path keeps exact activations and stays under the tight 1.5e-2.
        require(max_rel_pre < (fp4_path ? 6e-2 : 1.5e-2), "NVFP4 MoE prefill relative RMSE too large");
        if (check_decode) {
            require(max_rel_dec < 5e-3, "NVFP4 MoE decode relative RMSE too large");
            // Decode keeps exact activations, so dec_vs_pre is only comparable when prefill also
            // does (BF16 path); the FP4 path adds activation-quantization noise by design.
            if (!fp4_path) require(max_rel_diff < 1.5e-2, "NVFP4 MoE decode vs prefill mismatch");
            require(split_bad == 0, "NVFP4 MoE split path not bit-identical");
        }
    };

    run_case(1, true);
    run_case(4, true);
    run_case(8, true);
    run_case(35, false);
    run_case(2048, false);  // production chunk size: exercises the fast-prefill gate + the TM=128 tile path

    // PICKLE_MOE_SHARED_FOLD parity: the shared expert folded into moe_up/moe_down must give the
    // bit-identical h, y_shared and X of the standalone linear_fp8 launches, at every width 1..8.
    if (moe_shared_fold_supported()) {
        constexpr int kSI = dims::kSharedInter;  // 512
        auto rand_e4m3 = [&]() {
            // finite E4M3: exponent 1..13 (no NaN 0x7f/0xff), random sign/mantissa
            const int e = 1 + int(rng() % 13), m = int(rng() % 8), sg = int(rng() % 2);
            return uint8_t((sg << 7) | (e << 3) | m);
        };
        std::vector<uint8_t> h_upc(std::size_t(2 * kSI) * kH), h_dnc(std::size_t(kH) * kSI);
        std::vector<__nv_bfloat16> h_ups(2 * kSI), h_dns(kH);
        for (auto& v : h_upc) v = rand_e4m3();
        for (auto& v : h_dnc) v = rand_e4m3();
        for (auto& v : h_ups) v = __float2bfloat16(0.002f * (1.0f + 0.5f * fdist(rng)));
        for (auto& v : h_dns) v = __float2bfloat16(0.004f * (1.0f + 0.5f * fdist(rng)));
        DeviceBuffer d_upc(h_upc.size()), d_dnc(h_dnc.size());
        DeviceBuffer d_ups(h_ups.size() * 2), d_dns(h_dns.size() * 2);
        d_upc.copy_from_host(h_upc.data(), h_upc.size());
        d_dnc.copy_from_host(h_dnc.data(), h_dnc.size());
        d_ups.copy_from_host(h_ups.data(), h_ups.size() * 2);
        d_dns.copy_from_host(h_dns.data(), h_dns.size() * 2);
        DeviceBuffer d_h_ref(std::size_t(MAXM_T) * kSI * 2), d_h_fold(std::size_t(MAXM_T) * kSI * 2);
        DeviceBuffer d_y_ref(std::size_t(MAXM_T) * kH * 4), d_y_fold(std::size_t(MAXM_T) * kH * 4);
        DeviceBuffer d_fold_ws(moe_decode_workspace_bytes());
        d_fold_ws.fill(0);
        MoeDecodeWorkspace fws = make_moe_decode_workspace(d_fold_ws.p);
        const auto* upc = static_cast<const uint8_t*>(d_upc.p);
        const auto* dnc = static_cast<const uint8_t*>(d_dnc.p);
        const auto* ups = static_cast<const __nv_bfloat16*>(d_ups.p);
        const auto* dns = static_cast<const __nv_bfloat16*>(d_dns.p);
        int fold_bad = 0;
        for (int rep = 0; rep < 3; ++rep) {
            for (int T = 1; T <= MAXM_T; ++T) {
                std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
                std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
                std::vector<float> h_inj(std::size_t(T) * 4), h_X0(std::size_t(T) * 4 * kH);
                for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
                for (int t = 0; t < T; ++t) {
                    for (int e = 0; e < kActiveExperts; ++e)
                        h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
                    h_router[std::size_t(t) * kRld + kE] = fdist(rng);
                }
                for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
                for (auto& v : h_X0) v = fdist(rng) * 0.2f;
                d_x.copy_from_host(h_x.data(), h_x.size() * 2);
                d_router.copy_from_host(h_router.data(), h_router.size() * 4);
                d_inj.copy_from_host(h_inj.data(), h_inj.size() * 4);
                const auto* xp = static_cast<const __nv_bfloat16*>(d_x.p);
                const auto* rp = static_cast<const float*>(d_router.p);
                const auto* ip = static_cast<const float*>(d_inj.p);
                auto* Xp = static_cast<float*>(d_X_dec.p);
                // reference: standalone shared expert GEMVs + routed decode
                d_X_dec.copy_from_host(h_X0.data(), h_X0.size() * 4);
                auto* href = static_cast<__nv_bfloat16*>(d_h_ref.p);
                auto* yref = static_cast<float*>(d_y_ref.p);
                linear_fp8(xp, T, {upc, ups, 2 * kSI, kH}, linear_swiglu(href), nullptr, 0, nullptr,
                           Fp8LinearPath::A16);
                linear_fp8(href, T, {dnc, dns, kH, kSI}, linear_shared_scale(yref, rp + kE, kRld),
                           nullptr, 0, nullptr, Fp8LinearPath::A16);
                moe_route_decode(rp, kRld, T, fws.idx, fws.wts, nullptr);
                moe_up_decode(xp, T, fws.idx, exp, fws.act, false, nullptr);
                moe_down_combine_decode(fws.act, T, fws.idx, fws.wts, exp, yref, ip, Xp, fws.ypart,
                                        fws.done, false, nullptr);
                std::vector<float> X_ref(h_X0.size()), y_ref(std::size_t(T) * kH);
                std::vector<__nv_bfloat16> hh_ref(std::size_t(T) * kSI);
                CUDA_CHECK(cudaDeviceSynchronize());
                d_X_dec.copy_to_host(X_ref.data(), X_ref.size() * 4);
                d_y_ref.copy_to_host(y_ref.data(), y_ref.size() * 4);
                d_h_ref.copy_to_host(hh_ref.data(), hh_ref.size() * 2);
                // fold
                d_X_dec.copy_from_host(h_X0.data(), h_X0.size() * 4);
                MoeSharedFold fold{xp, upc, ups, static_cast<__nv_bfloat16*>(d_h_fold.p), dnc, dns,
                                   static_cast<float*>(d_y_fold.p), rp + kE, kRld, fws.fold_done};
                moe_route_decode(rp, kRld, T, fws.idx, fws.wts, nullptr);
                moe_up_decode(xp, T, fws.idx, exp, fws.act, false, nullptr, &fold);
                moe_down_combine_decode(fws.act, T, fws.idx, fws.wts, exp, nullptr, ip, Xp, fws.ypart,
                                        fws.done, false, nullptr, {}, &fold);
                std::vector<float> X_fold(h_X0.size()), y_fold(std::size_t(T) * kH);
                std::vector<__nv_bfloat16> hh_fold(std::size_t(T) * kSI);
                CUDA_CHECK(cudaDeviceSynchronize());
                d_X_dec.copy_to_host(X_fold.data(), X_fold.size() * 4);
                d_y_fold.copy_to_host(y_fold.data(), y_fold.size() * 4);
                d_h_fold.copy_to_host(hh_fold.data(), hh_fold.size() * 2);
                const bool h_ok = std::memcmp(hh_ref.data(), hh_fold.data(), hh_ref.size() * 2) == 0;
                const bool y_ok = std::memcmp(y_ref.data(), y_fold.data(), y_ref.size() * 4) == 0;
                const bool x_ok = std::memcmp(X_ref.data(), X_fold.data(), X_ref.size() * 4) == 0;
                bool x_changed = false;
                for (std::size_t i = 0; i < X_ref.size(); ++i) x_changed |= X_ref[i] != h_X0[i];
                if (!h_ok || !y_ok || !x_ok || !x_changed) {
                    std::cerr << "  SHARED FOLD MISMATCH T=" << T << " h=" << h_ok << " y=" << y_ok
                              << " X=" << x_ok << " X-written=" << x_changed << "\n";
                    ++fold_bad;
                }
            }
        }
        std::cout << "  shared-expert fold parity T=1..8 x3: " << (fold_bad == 0 ? "bit-identical" : "MISMATCH")
                  << "\n";
        require(fold_bad == 0, "shared-expert fold not bit-identical");
    }
}

void test_quantizers() {
    std::mt19937 rng(123);
    std::normal_distribution<float> ndist(0.0f, 0.03f);

    // 1. FP8 row quantizer round-trip.
    constexpr int N = 256, K = 2048;
    std::vector<__nv_bfloat16> h_src(N * K);
    for (auto& v : h_src) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_src(h_src.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(N * K);
    DeviceBuffer d_scales(N * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_src.p), N, K,
                             static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    std::vector<uint8_t> h_codes(N * K);
    std::vector<__nv_bfloat16> h_scales(N);
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.p, h_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.p, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double err_sq = 0.0, ref_sq = 0.0;
    for (int n = 0; n < N; ++n) {
        const double sc = bf16_to_f64(h_scales[n]);
        for (int k = 0; k < K; ++k) {
            const double ref = bf16_to_f64(h_src[n * K + k]);
            const double got = e4m3_decode(h_codes[n * K + k]) * sc;
            err_sq += (got - ref) * (got - ref);
            ref_sq += ref * ref;
        }
    }
    const double fp8_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_fp8_row rel_rmse=" << fp8_rel << "\n";
    require(fp8_rel < 0.04, "FP8 row quantization error too large");

    // 2. NVFP4 expert quantizer (interleaved gate_up) round-trip.
    constexpr int E = 4, EN = 2 * kI, EK = kH;
    std::vector<__nv_bfloat16> h_esrc(std::size_t(E) * EN * EK);
    for (auto& v : h_esrc) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_esrc(h_esrc.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ecodes(std::size_t(E) * EN * (EK / 2));
    DeviceBuffer d_escales(std::size_t(E) * EN * (EK / 16));
    DeviceBuffer d_efac(std::size_t(E) * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_esrc.p, h_esrc.data(), d_esrc.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_nvfp4_experts(static_cast<const __nv_bfloat16*>(d_esrc.p), E, EN, EK, true,
                                   static_cast<uint8_t*>(d_ecodes.p),
                                   static_cast<uint8_t*>(d_escales.p),
                                   static_cast<float*>(d_efac.p), nullptr);
    std::vector<uint8_t> h_ecodes(d_ecodes.bytes);
    std::vector<uint8_t> h_escales(d_escales.bytes);
    std::vector<float> h_efac(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_efac.data(), d_efac.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        const double fac = double(h_efac[e]);
        for (int row = 0; row < EN; ++row) {
            const int src_row = (row & 1) ? (kI + (row >> 1)) : (row >> 1);
            for (int blk = 0; blk < EK / 16; ++blk) {
                const double sc = e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (EK / 16) + blk]) * fac;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = h_ecodes[(std::size_t(e) * EN + row) * (EK / 2) + blk * 8 + j];
                    const double r0 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j]);
                    const double r1 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j + 1]);
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_nvfp4_experts rel_rmse=" << fp4_rel << "\n";
    require(fp4_rel < 0.16, "NVFP4 expert quantization error too large");

    // 3. FP8 block-128 expert quantizer (separate gate + up interleaved into w13) round-trip.
    constexpr int GN = kI, GK = kH;
    const int sr = GN / 128, sc_cols = GK / 128;
    std::vector<uint8_t> h_g8(std::size_t(E) * GN * GK), h_u8(std::size_t(E) * GN * GK);
    std::vector<float> h_gs(std::size_t(E) * sr * sc_cols), h_us(std::size_t(E) * sr * sc_cols);
    std::uniform_real_distribution<float> scdist(0.002f, 0.02f);
    for (auto& s : h_gs) s = scdist(rng);
    for (auto& s : h_us) s = scdist(rng);
    for (std::size_t i = 0; i < h_g8.size(); ++i) {
        h_g8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
        h_u8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
    }
    DeviceBuffer d_g8(h_g8.size()), d_u8(h_u8.size());
    DeviceBuffer d_gs(h_gs.size() * sizeof(float)), d_us(h_us.size() * sizeof(float));
    DeviceBuffer d_gfac2(E * sizeof(float)), d_ufac2(E * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_g8.p, h_g8.data(), h_g8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u8.p, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us.p, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice));
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_g8.p),
                                           static_cast<const float*>(d_gs.p), E, GN, GK, 2, 0,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_gfac2.p), nullptr);
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_u8.p),
                                           static_cast<const float*>(d_us.p), E, GN, GK, 2, 1,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_ufac2.p), nullptr);
    std::vector<float> h_gf2(E), h_uf2(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gf2.data(), d_gfac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uf2.data(), d_ufac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        for (int row = 0; row < EN; ++row) {
            const bool is_up  = (row & 1) != 0;
            const int src_row = row >> 1;
            const double fac  = double(is_up ? h_uf2[e] : h_gf2[e]);
            const auto& src8  = is_up ? h_u8 : h_g8;
            const auto& srcs  = is_up ? h_us : h_gs;
            for (int blk = 0; blk < GK / 16; ++blk) {
                const double sc =
                    e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (GK / 16) + blk]) * fac;
                const double bs =
                    double(srcs[(std::size_t(e) * sr + (src_row >> 7)) * sc_cols + (blk >> 3)]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b =
                        h_ecodes[(std::size_t(e) * EN + row) * (GK / 2) + blk * 8 + j];
                    const std::size_t off =
                        (std::size_t(e) * GN + src_row) * GK + blk * 16 + 2 * j;
                    const double r0 = e4m3_decode(src8[off]) * bs;
                    const double r1 = e4m3_decode(src8[off + 1]) * bs;
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp8_fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_fp8_block128_to_nvfp4_experts rel_rmse=" << fp8_fp4_rel << "\n";
    require(fp8_fp4_rel < 0.16, "FP8->NVFP4 expert quantization error too large");
}

}  // namespace

int main() {
    std::cout << "[test_nvfp4_moe]\n";
    test_nvfp4_moe_decode_and_prefill();
    test_quantizers();
    std::cout << "PASS\n";
    return 0;
}
