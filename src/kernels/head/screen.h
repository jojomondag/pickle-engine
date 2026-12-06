#pragma once

// Screened NVFP4 proxy lm_head for decode widths.
//
// The lm_head GEMM (at most 16 token rows x 248320 vocabulary rows, K = 2048) normally streams
// 485 MiB of FP8 row-scaled weights (~300 us at DRAM speed) to produce a handful of logit columns.
// The screened path streams a 287 MB NVFP4 proxy copy of the same head instead, screens the top
// candidates per token from that stream, and rescores exactly those from the FP8 weights.
// Every non-candidate column keeps its approximate (proxy) value in the FP32 logits buffer;
// candidate columns are overwritten with the exact FP8 value.
//
// Layouts (nvfp4 = 4-bit E2M1 codes with one UE4M3 block scale per 16 values):
//   proxy codes   gmem [248320][1024]  byte j = (val[2j+1] << 4) | val[2j]
//   proxy scales  gmem [248320][128]   one UE4M3 per 16 values
//   proxy gs      gmem [248320]        FP32 row scale gv = amax(v) / (6 * 448)
//   act codes     ws   [16][1024], act scales ws [16][128], act gs ws [16] FP32
//   candidates    ws   [16][1 + kLmScreenMaxCap] I32: count, then vocabulary ids by proxy
//                      descending (ties to the lower id)
#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace qwengine::model {
struct Fp8Weight;
}

namespace qwengine::kernels {

// Rows of the quantized activation plane: the decode width the screen is built for.
inline constexpr std::int32_t kLmScreenRows = 16;
// Largest candidate count per token lm_head_screen() accepts.
inline constexpr std::int32_t kLmScreenMaxCap = 512;

// Device-resident NVFP4 proxy copy of the lm_head weights (~287 MB for 248320 x 2048).
struct LmHeadProxy {
    DeviceBuffer buf;
    const std::uint8_t* codes  = nullptr;  // [n][k / 2]
    const std::uint8_t* scales = nullptr;  // [n][k / 16]
    const float* gs            = nullptr;  // [n]
};

// Quantizes the FP8-row-scaled lm_head weights into the proxy: per row v the exact dequantized
// value cos*scale is re-encoded as NVFP4 at the row scale gs[v] = amax / (6 * 448). Requires
// k == 2048 and 128 | k. The build is a one-off; `s` orders it.
void lm_head_proxy_build(const model::Fp8Weight& w, LmHeadProxy* out, cudaStream_t s);

// Screen workspace: the quantized rows of the current step and the candidate lists.
struct LmScreenWs {
    DeviceBuffer act_codes;   // [kLmScreenRows][k / 2]
    DeviceBuffer act_scales;  // [kLmScreenRows][k / 16]
    DeviceBuffer act_gs;      // [kLmScreenRows] FP32
    DeviceBuffer cand;        // [kLmScreenRows][1 + kLmScreenMaxCap] I32
};

// Allocates the four workspace buffers once (they are reused by every lm_head_screen call).
LmScreenWs make_lm_head_screen_workspace();

/**
 * Screened logits for `rows` (clamped to kLmScreenRows) BF16 mix rows of K = 2048 values:
 *   1. quantize the rows into the NVFP4 activation plane (remaining rows zero-padded);
 *   2. proxy GEMM over all 248320 vocabulary rows: logits[t][v] = acc * act_gs[t] * proxy.gs[v]
 *      (FP32, every row, every column);
 *   3. per token keep candidates {v : logits[t][v] >= max_v logits[t][v] - delta}, at most
 *      `cap` of them (top-cap by proxy value, ties to the lower id), into ws->cand;
 *   4. rescore each candidate (t, v) from the exact FP8 weights:
 *      logits[t][v] = sum_k mix[t][k] * code[v][k] * scale[v].
 * `cap` is clamped to [1, kLmScreenMaxCap]; delta <= 0 leaves the proxy logits untouched.
 * logits is FP32 [rows][248320], mix is BF16 [rows][2048]. The four launches form one
 * programmatic-dependent-launch chain, so the call is CUDA-graph capturable.
 */
void lm_head_screen(const LmHeadProxy& p, const model::Fp8Weight& full, const __nv_bfloat16* mix,
                    std::int32_t rows, float* logits, LmScreenWs* ws, float delta, std::int32_t cap,
                    cudaStream_t s);

// PICKLE_LM_SCREEN=<0|1>, default 0: the screened proxy lm_head for rows <= kLmScreenRows. It is
// built at load only when enabled. Under SAMPLING it hurts real decode (iter12: real -45%, code 0/5):
// the drafter and the verifier both land on the screen's degenerate argmax, so spec acceptance
// collapses (46% -> 15% on the desktop) and the extra launches are pure cost. Greedy keeps winning on
// it (svg 1275), so =1 restores the old behaviour. Default OFF = the wezgine-boost behaviour.
inline bool lm_screen_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("PICKLE_LM_SCREEN");
        return (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) != 0 : false;
    }();
    return on;
}

// Candidate window: rows whose proxy logit is at least best - delta, at most lm_screen_cap() of
// them (top-cap by proxy value, ties to the lower id). PICKLE_LM_SCREEN_DELTA, default 4.0;
// PICKLE_LM_SCREEN_CAP, default kLmScreenMaxCap.
inline float lm_screen_delta() {
    static const float d = [] {
        const char* e = std::getenv("PICKLE_LM_SCREEN_DELTA");
        return (e != nullptr && e[0] != '\0') ? std::strtof(e, nullptr) : 4.0f;
    }();
    return d;
}

inline std::int32_t lm_screen_cap() {
    static const std::int32_t c = [] {
        const char* e = std::getenv("PICKLE_LM_SCREEN_CAP");
        return (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : kLmScreenMaxCap;
    }();
    return c;
}

}  // namespace qwengine::kernels
