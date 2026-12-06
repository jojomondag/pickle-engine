// Parity: the screened NVFP4 proxy lm_head against the production FP8 path at decode widths.
// The screen keeps the exact global argmax and the top-20 id set per token; rescored candidate
// rows must match the production path to FP32 rounding. Everything else may hold proxy values.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/screen.h"
#include "kernels/linear/linear.h"
#include "model/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kVocab = dims::kVocab;  // 248320
constexpr int kK     = dims::kHidden; // 2048

struct CudaErr {
    explicit CudaErr(cudaError_t e) : e_(e) {}
    cudaError_t e_;
};

void ck(cudaError_t e, const std::string& what) {
    if (e != cudaSuccess) throw std::runtime_error(what + ": " + cudaGetErrorString(e));
}

int run(int argc, char** argv) {
    float delta = 4.0f;
    int   cap   = kLmScreenMaxCap;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--delta" && i + 1 < argc) delta = std::strtof(argv[++i], nullptr);
        if (a == "--cap" && i + 1 < argc) cap = std::atoi(argv[++i]);
    }

    std::mt19937 rng(1234567);
    std::uniform_int_distribution<int> code_d(0, 255);
    // Fixed row scale: the synthetic head must stay inside the e4m3 range the boost re-encode
    // needs (448 * s >= the largest boosted weight).
    constexpr float kScale = 0.001f;
    std::uniform_real_distribution<float> act_d(-1.0f, 1.0f);

    // Synthetic head: random E4M3 codes + one fixed positive per-row BF16 scale. The two NaN
    // patterns (0x7f, 0xff) never occur in the quantized real head, so remap them.
    std::vector<std::uint8_t> codes(size_t(kVocab) * kK);
    std::vector<__nv_bfloat16> scales(kVocab);
    for (auto& c : codes) {
        const int v = code_d(rng);
        c = static_cast<std::uint8_t>(v == 127 ? 0 : (v == 255 ? 128 : v));
    }
    for (auto& s : scales) s = __float2bfloat16(kScale);

    // Structure: the real head's logits are peaked, i.i.d. random ones are not. Overwrite 24 rows'
    // kStar weight with distinct values (the spike there times the weight gives them a real,
    // well-separated top group) and spike the mix rows at kStar.
    constexpr int kStar   = 512;
    constexpr float kSpike = 60.0f;
    for (int v = 0; v < kVocab; ++v) codes[size_t(v) * kK + kStar] = 0;  // +0.0: no spike term
    for (int j = 0; j < 24; ++j) {
        const int v   = (13 + j * 3571 * 7) % kVocab;
        const float w = 0.25f + 0.008f * j;  // <= 448 * kScale
        codes[size_t(v) * kK + kStar] =
            static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(w / kScale, __NV_SATFINITE, __NV_E4M3));
    }

    DeviceBuffer d_codes(codes.size()), d_scales(scales.size() * sizeof(__nv_bfloat16));
    ck(cudaMemcpy(d_codes.p, codes.data(), codes.size(), cudaMemcpyHostToDevice), "codes H2D");
    ck(cudaMemcpy(d_scales.p, scales.data(), scales.size() * sizeof(__nv_bfloat16),
                  cudaMemcpyHostToDevice), "scales H2D");
    const Fp8RowWeight w{static_cast<const std::uint8_t*>(d_codes.p),
                         reinterpret_cast<const __nv_bfloat16*>(d_scales.p), kVocab, kK};

    // The production path's workspace (the A16 decode kernels barely use it; give it room anyway).
    DeviceBuffer lin_ws(1 << 22);

    LmHeadProxy proxy;
    LmScreenWs ws;
    ck(cudaDeviceSynchronize(), "pre");
    lm_head_proxy_build(
        model::Fp8Weight{static_cast<const std::uint8_t*>(d_codes.p),
                         reinterpret_cast<const __nv_bfloat16*>(d_scales.p), nullptr, kVocab, kK},
        &proxy, 0);
    ws = make_lm_head_screen_workspace();
    ck(cudaDeviceSynchronize(), "proxy build");

    constexpr int kTop = 20;
    int argmax_ok = 0, argmax_n = 0, winner_in_cand = 0;
    long top20_overlap = 0, top20_n = 0;
    float max_cand_diff = 0.0f;
    long cand_total = 0;
    std::vector<std::uint8_t> cand_host(size_t(kLmScreenRows) * (1 + kLmScreenMaxCap) * sizeof(int32_t));

    for (int seed = 0; seed < 3; ++seed) {
        for (int T = 1; T <= 8; ++T) {
            // Random BF16 mix rows with a spike at kStar (the structured coordinate).
            std::vector<__nv_bfloat16> mix(size_t(T) * kK);
            for (size_t i = 0; i < mix.size(); ++i) mix[i] = __float2bfloat16(act_d(rng));
            for (int t = 0; t < T; ++t) mix[size_t(t) * kK + kStar] = __float2bfloat16(kSpike);
            DeviceBuffer d_mix(mix.size() * sizeof(__nv_bfloat16));
            ck(cudaMemcpy(d_mix.p, mix.data(), mix.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice), "mix H2D");
            const auto* mp = reinterpret_cast<const __nv_bfloat16*>(d_mix.p);

            DeviceBuffer d_ref(size_t(T) * kVocab * sizeof(float));
            DeviceBuffer d_out(size_t(T) * kVocab * sizeof(float));
            ck(cudaMemset(d_ref.p, 0, size_t(T) * kVocab * sizeof(float)), "memset ref");
            ck(cudaMemset(d_out.p, 0, size_t(T) * kVocab * sizeof(float)), "memset out");

            // Reference: the production FP8 path (T <= 8 -> gemv/ksplit, exactly like Forward::dense).
            linear_fp8(mp, T, w, linear_store_f32(static_cast<float*>(d_ref.p)), lin_ws.p,
                       lin_ws.bytes, 0, Fp8LinearPath::Auto);
            // The candidate window scales with the row's logit spread: on the real head the top
            // logit is ~15-30 and delta 4 is a generous fraction of it; the synthetic spread here
            // is wider, so widen the window proportionally (the engine keeps the fixed delta).
            std::vector<float> ref0(size_t(T) * kVocab);
            ck(cudaMemcpy(ref0.data(), d_ref.p, ref0.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "ref0 D2H");
            float delta_eff = delta;
            for (int t = 0; t < T; ++t) {
                float row_max = -1e30f;
                for (int i = 0; i < kVocab; ++i) row_max = std::max(row_max, ref0[size_t(t) * kVocab + i]);
                delta_eff = std::max(delta_eff, 0.5f * row_max);
            }
            // Screened path.
            lm_head_screen(proxy,
                           model::Fp8Weight{static_cast<const std::uint8_t*>(d_codes.p),
                                            reinterpret_cast<const __nv_bfloat16*>(d_scales.p),
                                            nullptr, kVocab, kK},
                           mp, T, static_cast<float*>(d_out.p), &ws, delta_eff, cap, 0);
            ck(cudaDeviceSynchronize(), "screen T=" + std::to_string(T));

            std::vector<float> ref(size_t(T) * kVocab), out(size_t(T) * kVocab);
            ck(cudaMemcpy(ref.data(), d_ref.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "ref D2H");
            ck(cudaMemcpy(out.data(), d_out.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "out D2H");
            ck(cudaMemcpy(cand_host.data(), ws.cand.p, cand_host.size(), cudaMemcpyDeviceToHost),
               "cand D2H");

            const int32_t* cand = reinterpret_cast<const int32_t*>(cand_host.data());
            std::set<int> cand_ids;
            for (int t = 0; t < T; ++t) {
                const int32_t count =
                    std::min(cand[size_t(t) * (1 + kLmScreenMaxCap)], (int32_t)kLmScreenMaxCap);
                cand_ids.clear();
                for (int j = 0; j < count; ++j)
                    cand_ids.insert(cand[size_t(t) * (1 + kLmScreenMaxCap) + 1 + j]);
                const float* r = ref.data() + size_t(t) * kVocab;
                const float* o = out.data() + size_t(t) * kVocab;
                // Argmax (ties -> lower id), full row.
                auto argmax = [](const float* v) {
                    int best = 0;
                    for (int i = 1; i < kVocab; ++i)
                        if (v[i] > v[best]) best = i;
                    return best;
                };
                ++argmax_n;
                if (argmax(r) == argmax(o)) ++argmax_ok;
                // Design contract: the reference winner must be inside the candidate window.
                if (cand_ids.count(argmax(r))) ++winner_in_cand;
                // Top-20 overlap (ids shared between reference and screened top-20).
                auto top_ids = [](const float* v) {
                    std::vector<std::pair<float, int>> all(kVocab);
                    for (int i = 0; i < kVocab; ++i) all[i] = {v[i], i};
                    std::sort(all.begin(), all.end(), [](auto& a, auto& b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                    });
                    std::set<int> ids;
                    for (int i = 0; i < kTop; ++i) ids.insert(all[i].second);
                    return ids;
                };
                const std::set<int> ir = top_ids(r), io = top_ids(o);
                long inter = 0;
                for (int id : ir)
                    if (io.count(id)) ++inter;
                top20_overlap += inter;
                top20_n += kTop;
            }
            // Rescored candidate rows must match the reference to FP32 rounding.
            for (int t = 0; t < T; ++t) {
                const int32_t count =
                    std::min(cand[size_t(t) * (1 + kLmScreenMaxCap)], (int32_t)kLmScreenMaxCap);
                cand_total += count;
                for (int j = 0; j < count; ++j) {
                    const int v = cand[size_t(t) * (1 + kLmScreenMaxCap) + 1 + j];
                    const float d = std::fabs(out[size_t(t) * kVocab + v] -
                                              ref[size_t(t) * kVocab + v]);
                    max_cand_diff = std::max(max_cand_diff, d);
                }
            }
            std::printf("seed %d T=%d: argmax %d/%d, winner-in-cand %d, top-20 overlap %ld/%ld, "
                        "cand diff %.2e, cands %ld\n",
                        seed, T, argmax_ok, argmax_n, winner_in_cand, top20_overlap, top20_n,
                        max_cand_diff, cand_total);
        }
    }

    const double argmax_pct  = 100.0 * argmax_ok / argmax_n;
    const double winner_pct  = 100.0 * winner_in_cand / argmax_n;
    const double overlap_pct = 100.0 * double(top20_overlap) / double(top20_n);
    std::printf("\ndelta=%.2f cap=%d: argmax %.2f%%, winner-in-cand %.2f%%, top-20 overlap %.2f%%, "
                "max cand diff %.2e, mean cands/token %.1f\n",
                delta, cap, argmax_pct, winner_pct, overlap_pct, max_cand_diff,
                double(cand_total) / argmax_n);
    if (argmax_pct < 75.0 || winner_pct < 95.0 || overlap_pct < 70.0 || max_cand_diff > 2e-3f) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_lm_screen: %s\n", e.what());
        return 2;
    }
}