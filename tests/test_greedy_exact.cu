// Exact greedy head (sup-exact-greedy): the served greedy lm_head (screened 2-bit proxy + FP8 rescore,
// src/model/screened_lm_head.cu) must return the TRUE argmax of the full FP8 head at every verify width.
//
// The synthetic head is adversarial for the proxy: in one stage-1 CTA range, tokens A and B have a large
// proxy score but a smaller true logit than token C, whose weights the 2-bit proxy under-estimates by more
// than the empirical 10-logit margin of PICKLE_GREEDY_EXACT. Every other row is zero.
//   test_greedy_exact sound     PICKLE_GREEDY_SOUND=1 (proven bound): must pick C at T = 1..8
//   test_greedy_exact full      PICKLE_GREEDY_FULL=1 (full-vocabulary rescore): must pick C
//   test_greedy_exact screened  no switch: must MISS C (pick A): shows the case defeats the plain screen
//   test_greedy_exact exact10   PICKLE_GREEDY_EXACT=1, margin 10: must MISS C: the empirical margin is not a proof
// (the two miss modes PASS when the miss happens; they guard the test's own adversarial construction)
// Each mode is its own process: the switches are read once per process.
#include "core/model_dims.h"
#include "model/step_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace qwengine;
using namespace qwengine::model;

constexpr int kVocab = dims::kVocab;   // 248320
constexpr int kK     = dims::kHidden;  // 2048

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::uint8_t e4m3(float v) {
  return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

int run(const std::string& mode, bool bench) {
  if (mode == "sound") setenv("PICKLE_GREEDY_SOUND", "1", 1);
  else if (mode == "full") setenv("PICKLE_GREEDY_FULL", "1", 1);
  else if (mode == "exact10") setenv("PICKLE_GREEDY_EXACT", "1", 1);
  else if (mode != "screened") throw std::runtime_error("mode: sound | full | screened | exact10");
  const bool expect_exact = mode == "sound" || mode == "full";

  // Tokens A < B < C in the same stage-1 CTA range (range 37 starts at tile 37*15520/170 = 3377).
  const int A = 3377 * 16 + 5, B = A + 1, C = A + 40;
  std::vector<std::uint8_t> codes(std::size_t(kVocab) * kK, 0);  // +0.0
  std::vector<__nv_bfloat16> scales(kVocab, __float2bfloat16(1.0f));
  // Only group 0 (dims 0..63) is non-zero; x = 2.0 there.
  //  C: one 3.0 and 63 x 1.875 -> 2-bit levels {3, 1, 1, ...}: true 2*(3 + 118.125) = 242.25, proxy 132.
  //  A, B: one 3.0, 32 x 2.0 (level 3), 31 x 0.25 (level 1): true 2*74.75 = 149.5, proxy 260.
  for (int i = 0; i < 64; ++i) {
    codes[std::size_t(C) * kK + i] = e4m3(i == 0 ? 3.0f : 1.875f);
    const float a = i == 0 ? 3.0f : (i <= 32 ? 2.0f : 0.25f);
    codes[std::size_t(A) * kK + i] = e4m3(a);
    codes[std::size_t(B) * kK + i] = e4m3(a);
  }
  // The proxy keeps A and B (top-2 of the range); the plain screen's bound on the dropped tokens is C's
  // proxy 132, and 149.5 >= 132 + 10, so the empirical rule does not rescore. The sound bound for C is
  // 132 + ~133 > 149.5: it rescores the range and finds C (242.25).
  std::uint8_t *d_codes = nullptr, *d_q2 = nullptr;
  __nv_bfloat16 *d_scales = nullptr, *d_mix = nullptr;
  const std::size_t q2_cb = std::size_t(kVocab) * (kK / 4);
  const std::size_t q2_sb = std::size_t(kVocab) * (kK / 64) * sizeof(std::uint16_t);
  ck(cudaMalloc(&d_codes, codes.size()), "codes");
  ck(cudaMalloc(&d_scales, scales.size() * sizeof(__nv_bfloat16)), "scales");
  ck(cudaMalloc(&d_q2, q2_cb + q2_sb), "q2");
  ck(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice), "h2d codes");
  ck(cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d sc");
  auto* d_q2s = reinterpret_cast<std::uint16_t*>(d_q2 + q2_cb);
  build_lm_head_q2_proxy(d_codes, d_scales, kVocab, kK, d_q2, d_q2s, nullptr);

  std::vector<__nv_bfloat16> mix(std::size_t(kStepMaxTokens) * kK, __float2bfloat16(0.0f));
  for (int r = 0; r < kStepMaxTokens; ++r)
    for (int i = 0; i < 64; ++i) mix[std::size_t(r) * kK + i] = __float2bfloat16(2.0f);
  ck(cudaMalloc(&d_mix, mix.size() * sizeof(__nv_bfloat16)), "mix");
  ck(cudaMemcpy(d_mix, mix.data(), mix.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d mix");

  StepInDev* d_in = nullptr;
  StepOutDev* d_out = nullptr;
  StepScratch* d_scratch = nullptr;
  kernels::GdnStepControl* d_gdn = nullptr;
  kernels::SamplingConfig* d_cfg = nullptr;
  ck(cudaMalloc(&d_in, sizeof(StepInDev)), "in");
  ck(cudaMalloc(&d_out, sizeof(StepOutDev)), "out");
  ck(cudaMalloc(&d_scratch, sizeof(StepScratch)), "scratch");
  ck(cudaMalloc(&d_gdn, sizeof(kernels::GdnStepControl)), "gdn");
  ck(cudaMalloc(&d_cfg, sizeof(kernels::SamplingConfig)), "cfg");
  ck(cudaMemset(d_scratch, 0, sizeof(StepScratch)), "scratch0");
  ck(cudaMemset(d_gdn, 0, sizeof(kernels::GdnStepControl)), "gdn0");
  const kernels::SamplingConfig cfg{};
  ck(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice), "cfg h2d");

  int failures = 0;
  const int want = expect_exact ? C : A;
  for (int T = 1; T <= kStepMaxTokens; ++T) {
    // drafts: a wrong draft (A), then all-correct drafts (C): the answer must not depend on them
    for (int variant = 0; variant < (T > 1 ? 2 : 1); ++variant) {
      StepInDev in{};
      in.k = T - 1;
      in.length = 100;
      for (int j = 0; j < kStepMaxTokens; ++j) {
        in.positions[j] = 100 + j;
        in.drafts[j] = variant == 0 ? A : C;
        in.tokens[j] = j == 0 ? 7 : in.drafts[j - 1];
      }
      ck(cudaMemcpy(d_in, &in, sizeof(in), cudaMemcpyHostToDevice), "in h2d");
      ck(cudaMemset(d_out, 0, sizeof(StepOutDev)), "out0");
      if (T == 1) {
        step_screened_lm_head_greedy_decode_1(d_mix, d_q2, d_q2s, d_codes, d_scales, kVocab, d_in, d_out,
                                              d_scratch, d_cfg, false, nullptr);
      } else {
        step_screened_lm_head_greedy_verify_accept(d_mix, T, d_q2, d_q2s, d_codes, d_scales, kVocab, d_in,
                                                   d_out, d_scratch, d_gdn, d_cfg, false, nullptr);
      }
      ck(cudaDeviceSynchronize(), "step");
      StepOutDev out{};
      ck(cudaMemcpy(&out, d_out, sizeof(out), cudaMemcpyDeviceToHost), "out d2h");
      // the terminal token is the argmax of the first row whose draft it rejects (or the bonus row)
      const int terminal = out.licensed[out.licensed_count - 1];
      // greedy acceptance with argmax C everywhere: drafts C are all accepted, draft A is rejected at row 0
      // exact: C everywhere, so drafts C are all accepted and draft A is rejected at row 0. Not exact: the
      // screen picks A, so drafts A are all accepted; drafts C are injected as candidates and C wins every row
      // (the draft-dependent argmax of the old path), so the miss shows only with drafts A and at T = 1.
      const int want_acc = (expect_exact && variant == 0) ? 0 : T - 1;
      const int want_term = (!expect_exact && variant == 1) ? C : want;
      const bool ok = terminal == want_term && out.accepted == want_acc;
      std::printf("%s T=%d drafts=%s: accepted %d terminal %d (want %d, %d) fb_ranges %d %s\n", mode.c_str(), T,
                  variant == 0 ? "A" : "C", out.accepted, terminal, want_acc, want_term, out.fb_rows, ok ? "ok" : "FAIL");
      failures += ok ? 0 : 1;
    }
  }
  if (bench) {
    // kernel time of the greedy head per step (drafts all correct: every row can decide the step)
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "ev");
    ck(cudaEventCreate(&e1), "ev");
    for (int T : {1, 2, 4, 8}) {
      StepInDev in{};
      in.k = T - 1;
      for (int j = 0; j < kStepMaxTokens; ++j) { in.positions[j] = j; in.drafts[j] = C; in.tokens[j] = C; }
      ck(cudaMemcpy(d_in, &in, sizeof(in), cudaMemcpyHostToDevice), "in h2d");
      constexpr int kIters = 300;
      for (int it = 0; it < kIters + 20; ++it) {
        if (it == 20) ck(cudaEventRecord(e0), "rec");
        if (T == 1) step_screened_lm_head_greedy_decode_1(d_mix, d_q2, d_q2s, d_codes, d_scales, kVocab, d_in,
                                                          d_out, d_scratch, d_cfg, false, nullptr);
        else step_screened_lm_head_greedy_verify_accept(d_mix, T, d_q2, d_q2s, d_codes, d_scales, kVocab, d_in,
                                                        d_out, d_scratch, d_gdn, d_cfg, false, nullptr);
      }
      ck(cudaEventRecord(e1), "rec");
      ck(cudaEventSynchronize(e1), "sync");
      float ms = 0.f;
      ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
      std::printf("bench %s T=%d: %.1f us per head call\n", mode.c_str(), T, 1000.f * ms / kIters);
    }
  }
  std::printf("%s: %s\n", mode.c_str(), failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc > 1 ? argv[1] : "sound", argc > 2 && std::string(argv[2]) == "bench");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
