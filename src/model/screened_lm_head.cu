// Screened 2-bit proxy lm_head for Qwen4-35B-A3B decode/verify (T <= 8, greedy).
// Uses Blackwell SM120 INT8 Tensor Cores (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// so Stage 1 runs at pure HBM bandwidth (~90 us) for ALL T = 1..8!
//
// Layout (tile-16, group-64):
//   tiles = ceil(vocab / 16) = 15,520 tiles of 16 rows.
//   For each tile ti and group g in 0..31 (64 dims):
//     q2_codes:  uint2[tiles][32][32]  (lane = groupID*4 + t -> {w_lo (row gID), w_hi (row gID+8)})
//                = 15520 * 32 * 32 * 8 = 127.14 MiB, 100% coalesced 256-byte warp loads!
//     q2_scales: uint32_t[tiles][32][8] (groupID -> packed half2 {scale(row gID), scale(row gID+8)})
//                = 15520 * 32 * 8 * 4  = 15.89 MiB.
//   Total proxy VRAM = 143.03 MiB (3.56x smaller than 509.1 MiB FP8 lm_head).

#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/head/sampling_device.cuh"
#include "kernels/head/sampling_workspace.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int kHidden    = dims::kHidden;  // 2048
constexpr int kGroups    = kHidden / 64;   // 32
constexpr int kStage2Cta = (kScreenCands + kStepMaxTokens + 7) / 8;

__device__ __forceinline__ float fp8_e4m3_to_f32(std::uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

__device__ __forceinline__ std::uint32_t quant2_sym(float v) {
  if (v < -2.0f) return 0u;
  if (v < 0.0f) return 1u;
  if (v < 2.0f) return 2u;
  return 3u;
}

__device__ __forceinline__ int32_t pack_s8x4(int v0, int v1, int v2, int v3) {
  return (v0 & 0xff) | ((v1 & 0xff) << 8) | ((v2 & 0xff) << 16) | ((v3 & 0xff) << 24);
}

__device__ __forceinline__ void mma_s8_m16n8k32(int (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                                std::uint32_t a2, std::uint32_t a3,
                                                std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Helper: quantize one row's 64-dim group g into 4 uint32 words (one per t=0..3) + half scale.
__device__ __forceinline__ void quant_row_group64(const std::uint8_t* lm_codes,
                                                  const __nv_bfloat16* lm_scales, int row, int rows,
                                                  int g, std::uint32_t (&packed)[4],
                                                  __half& out_scale) {
  if (row >= rows) {
    packed[0] = packed[1] = packed[2] = packed[3] = 0u;
    out_scale = __float2half_rn(0.0f);
    return;
  }
  const std::uint8_t* wrow = lm_codes + std::int64_t(row) * kHidden + g * 64;
  const float row_scale    = __bfloat162float(lm_scales[row]);

  float vals[64];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 q = *reinterpret_cast<const uint4*>(wrow + i * 16);
    const std::uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t w = words[j];
      const float f0 = fp8_e4m3_to_f32(static_cast<std::uint8_t>(w & 0xffu));
      const float f1 = fp8_e4m3_to_f32(static_cast<std::uint8_t>((w >> 8) & 0xffu));
      const float f2 = fp8_e4m3_to_f32(static_cast<std::uint8_t>((w >> 16) & 0xffu));
      const float f3 = fp8_e4m3_to_f32(static_cast<std::uint8_t>((w >> 24) & 0xffu));
      const int idx = i * 16 + j * 4;
      vals[idx + 0] = f0;
      vals[idx + 1] = f1;
      vals[idx + 2] = f2;
      vals[idx + 3] = f3;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
  }

  const float s_raw = amax * (1.0f / 3.0f);
  const float inv_s = s_raw > 1.0e-12f ? (1.0f / s_raw) : 0.0f;
  out_scale = __float2half_rn(s_raw * row_scale);

  // Pack for m16n8k32: word t (t=0..3) has byte b (b=0..3) holding:
  //   bits 0..1: q[0  + 4*t + b]  (MMA 0, a0/a1)
  //   bits 2..3: q[16 + 4*t + b]  (MMA 0, a2/a3)
  //   bits 4..5: q[32 + 4*t + b]  (MMA 1, a0/a1)
  //   bits 6..7: q[48 + 4*t + b]  (MMA 1, a2/a3)
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    std::uint32_t word = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const std::uint32_t c0 = quant2_sym(vals[0 + 4 * t + b] * inv_s);
      const std::uint32_t c1 = quant2_sym(vals[16 + 4 * t + b] * inv_s);
      const std::uint32_t c2 = quant2_sym(vals[32 + 4 * t + b] * inv_s);
      const std::uint32_t c3 = quant2_sym(vals[48 + 4 * t + b] * inv_s);
      const std::uint32_t bv = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
      word |= (bv << (8 * b));
    }
    packed[t] = word;
  }
}

// 1 CTA = 1 tile of 16 rows. 256 threads = 8 groupIDs x 32 groups!
__launch_bounds__(256) __global__
    void build_lm_head_q2_proxy_kernel(const std::uint8_t* __restrict__ lm_codes,
                                       const __nv_bfloat16* __restrict__ lm_scales,
                                       std::int32_t rows,
                                       uint2* __restrict__ q2_codes,
                                       std::uint32_t* __restrict__ q2_scales) {
  const int ti  = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int g   = tid & 31;  // group 0..31
  const int gID = tid >> 5;  // 0..7
  const int r0  = ti * 16 + gID;
  const int r1  = ti * 16 + gID + 8;

  std::uint32_t p0[4], p1[4];
  __half s0, s1;
  quant_row_group64(lm_codes, lm_scales, r0, rows, g, p0, s0);
  quant_row_group64(lm_codes, lm_scales, r1, rows, g, p1, s1);

  const std::int64_t c_base = (std::int64_t(ti) * kGroups + g) * 32 + gID * 4;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    q2_codes[c_base + t] = make_uint2(p0[t], p1[t]);
  }
  const __half2 hs = __halves2half2(s0, s1);
  q2_scales[(std::int64_t(ti) * kGroups + g) * 8 + gID] = *reinterpret_cast<const std::uint32_t*>(&hs);
}

// Sound = true (PICKLE_GREEDY_SOUND, sup-exact-greedy): besides the proxy score P_v, every token gets a
// PROVEN upper bound U_v >= its exact FP8-head logit (and >= its FP32 score in stage 2 or the fallback), and cta_bound /
// screen_bound hold max U_v over the tokens the CTA dropped (instead of max P_v). Derivation, per 64-dim
// group g, with w^_i = rs_v * w_fp8_i the true scaled weight, w~_i = l_i * ws (l_i in {-3,-1,1,3}, ws the
// fp16 group scale) the proxy weight, x the BF16 hidden and x~_i = sc * q_i its int8 copy:
//   w^.x - w~.x~ = (w^ - w~).x + w~.(x - x~)
//   |w^_i - w~_i| <= s_true*(1+1e-6) + 3|ws - s_true| <= 1.002*ws + 1.3e-7   (nearest of 4 levels spaced
//                    2*s_true covering [-amax, amax]; fp16 rounding of ws: rel 2^-11, abs 2^-25 subnormal)
//   |x_i - x~_i|  <= 0.5001*sc + 1e-9 (round to nearest of sc*q; amax ~ 0: q = 0, |x_i| < 1.3e-10)
//   so |(w^.x - w~.x~)_g| <= (1.002*ws + 1.3e-7)*|x_g|_1 + 3*ws*64*(0.5001*sc + 1e-9)
// We use B_g = ws*(1.03*|x_g|_1 + 96.1*sc + 2e-7) + 3e-7*|x_g|_1: the extra 2.8 % of the first term
// covers every FP32 rounding (the proxy's 32 fmaf, < 6e-6 of sum|term_g|; the exact scorers' own FP32
// accumulation, stage 2's fmaf chain or the fallback's MMA, < 1e-3*ws*|x_g|_1; the bound's own fmaf), and U_v = P_v + sum_g B_g + 1e-4. A dropped token can beat
// the winner (FP32 score of a token that WAS scored exactly) only if U_v >= winner, so skipping a CTA range
// whose max U_v < winner is exact, not empirical. The bound is a Hoelder (L1 x Linf) bound: sound, but it
// sums the per-element proxy error coherently.
template <int T, int TopPerCta = 2, bool Dump = false, bool Sound = false>
__launch_bounds__(256, 3) __global__
    void screen_q2_stage1_mma_kernel(const __nv_bfloat16* __restrict__ mix,
                                     const uint2* __restrict__ q2_codes,
                                     const std::uint32_t* __restrict__ q2_scales,
                                     std::int32_t vocab,
                                     StepScratch* __restrict__ scratch,
                                     float* __restrict__ dump = nullptr) {
  // xq[g][n][word]: n in 0..7 (token), word in 0..15 (4-byte int8x4 chunks of 64 dims)
  // Layout [32][16][8] -> bank-conflict-free access by (gID=0..7, t=0..3)
  __shared__ std::uint32_t xq[kGroups][16][8];
  __shared__ float xs[kGroups][8];
  __shared__ float sum_x3[kGroups][8];
  // Per-CTA warp reduction buffer: 8 warps x 8 groupIDs = 64 entries per token (for top-2).
  __shared__ float red_s1[T][64];
  __shared__ std::int32_t red_id1[T][64];
  __shared__ float red_s2[T][64];
  __shared__ std::int32_t red_id2[T][64];
  // Sound: per-group bound coefficient (B_g = ws * c1), per-row constant, per-entry upper bounds.
  __shared__ float c1s[Sound ? kGroups : 1][8];
  __shared__ float n1s[Sound ? kGroups : 1][8];
  __shared__ float c0row[8];
  __shared__ float red_u1[Sound ? T : 1][64];
  __shared__ float red_u2[Sound ? T : 1][64];
  __shared__ float red_d[Sound ? T : 1][64];

  kernels::pdl_wait();
  kernels::pdl_trigger();
  mix = kernels::pdl_coherent(mix);

  const int tid = int(threadIdx.x);
  // Zero-init padding tokens (t >= T) and quantize active tokens (t < T) in parallel (256 threads = 8*32).
  {
    const int t = tid >> 5;
    const int g = tid & 31;
    if (t < T) {
      const __nv_bfloat16* xp = mix + std::int64_t(t) * kHidden + g * 64;
      float fv[64];
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint4 v = *reinterpret_cast<const uint4*>(xp + i * 8);
        const auto* b = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float f = __bfloat162float(b[j]);
          fv[i * 8 + j] = f;
          amax = fmaxf(amax, fabsf(f));
        }
      }
      const float sc  = amax * (1.0f / 127.0f);
      const float inv = sc > 1.0e-12f ? (1.0f / sc) : 0.0f;
      int sum_q = 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int q0 = __float2int_rn(fv[j * 4 + 0] * inv);
        const int q1 = __float2int_rn(fv[j * 4 + 1] * inv);
        const int q2 = __float2int_rn(fv[j * 4 + 2] * inv);
        const int q3 = __float2int_rn(fv[j * 4 + 3] * inv);
        sum_q += q0 + q1 + q2 + q3;
        xq[g][j][t] = static_cast<std::uint32_t>(pack_s8x4(q0, q1, q2, q3));
      }
      xs[g][t]     = sc;
      sum_x3[g][t] = 3.0f * float(sum_q);
      if constexpr (Sound) {
        float n1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 64; ++j) n1 += fabsf(fv[j]);
        n1 *= 1.0001f;  // FP32 rounding of the sum itself
        n1s[g][t] = n1;
        c1s[g][t] = 1.03f * n1 + 96.1f * sc + 2.0e-7f;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) xq[g][j][t] = 0u;
      xs[g][t]     = 0.0f;
      sum_x3[g][t] = 0.0f;
      if constexpr (Sound) { n1s[g][t] = 0.0f; c1s[g][t] = 0.0f; }
    }
  }
  __syncthreads();
  if constexpr (Sound) {
    if (tid < 8) {
      float c0 = 0.0f;
      for (int g = 0; g < kGroups; ++g) c0 += n1s[g][tid];
      c0row[tid] = 3.0e-7f * 1.001f * c0 + 1.0e-4f;
    }
    __syncthreads();
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gID  = lane >> 2;  // 0..7 (row offset within tile16)
  const int t    = lane & 3;   // 0..3 (owns tokens 2*t and 2*t+1)
  const int tok0 = 2 * t;
  const int tok1 = 2 * t + 1;

  const int total_tiles = (vocab + 15) / 16;
  const int tile_start  = static_cast<int>((std::int64_t(blockIdx.x) * total_tiles) / kScreenCtas);
  const int tile_end    = static_cast<int>((std::int64_t(blockIdx.x + 1) * total_tiles) / kScreenCtas);

  // Each lane only tracks top-2 for its 2 owned tokens (tok0, tok1) -> 8 regs total even at T=8!
  float b1_s0 = -INFINITY, b2_s0 = -INFINITY;
  float b1_s1 = -INFINITY, b2_s1 = -INFINITY;
  std::int32_t b1_id0 = tile_start * 16, b2_id0 = tile_start * 16;
  std::int32_t b1_id1 = tile_start * 16, b2_id1 = tile_start * 16;
  // Sound: upper bounds of the two kept tokens, and the max upper bound of every token this lane dropped
  float u1_0 = -INFINITY, u2_0 = -INFINITY, d_0 = -INFINITY;
  float u1_1 = -INFINITY, u2_1 = -INFINITY, d_1 = -INFINITY;

  for (int ti = tile_start + warp; ti < tile_end; ti += 8) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bb0 = 0.0f, bb1 = 0.0f, bb2 = 0.0f, bb3 = 0.0f;  // Sound: sum_g B_g per (row, token)
    const std::int64_t tile_c_base = std::int64_t(ti) * kGroups * 32 + lane;
    const std::int64_t tile_s_base = std::int64_t(ti) * kGroups * 8 + gID;

    for (int g = 0; g < kGroups; ++g) {
      const uint2 wp = __ldg(&q2_codes[tile_c_base + g * 32]);
      const std::uint32_t s_raw = __ldg(&q2_scales[tile_s_base + g * 8]);
      const float2 ws2 = __half22float2(*reinterpret_cast<const __half2*>(&s_raw));

      // MMA 0: K = 0..31 (bits 0..1 and 2..3)
      const std::uint32_t a0 = wp.x & 0x03030303u;
      const std::uint32_t a1 = wp.y & 0x03030303u;
      const std::uint32_t a2 = (wp.x >> 2) & 0x03030303u;
      const std::uint32_t a3 = (wp.y >> 2) & 0x03030303u;
      const std::uint32_t b0 = xq[g][t][gID];
      const std::uint32_t b1 = xq[g][t + 4][gID];

      int d[4] = {0, 0, 0, 0};
      mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

      // MMA 1: K = 32..63 (bits 4..5 and 6..7)
      const std::uint32_t a0b = (wp.x >> 4) & 0x03030303u;
      const std::uint32_t a1b = (wp.y >> 4) & 0x03030303u;
      const std::uint32_t a2b = (wp.x >> 6) & 0x03030303u;
      const std::uint32_t a3b = (wp.y >> 6) & 0x03030303u;
      const std::uint32_t b0b = xq[g][t + 8][gID];
      const std::uint32_t b1b = xq[g][t + 12][gID];
      mma_s8_m16n8k32(d, a0b, a1b, a2b, a3b, b0b, b1b);

      const float xs0 = xs[g][tok0];
      const float s30 = sum_x3[g][tok0];
      acc0 = fmaf((2.0f * float(d[0]) - s30), ws2.x * xs0, acc0);
      acc2 = fmaf((2.0f * float(d[2]) - s30), ws2.y * xs0, acc2);
      if constexpr (Sound) {
        const float c10 = c1s[g][tok0];
        bb0 = fmaf(ws2.x, c10, bb0);
        bb2 = fmaf(ws2.y, c10, bb2);
      }
      if (tok1 < T) {
        const float xs1 = xs[g][tok1];
        const float s31 = sum_x3[g][tok1];
        acc1 = fmaf((2.0f * float(d[1]) - s31), ws2.x * xs1, acc1);
        acc3 = fmaf((2.0f * float(d[3]) - s31), ws2.y * xs1, acc3);
        if constexpr (Sound) {
          const float c11 = c1s[g][tok1];
          bb1 = fmaf(ws2.x, c11, bb1);
          bb3 = fmaf(ws2.y, c11, bb3);
        }
      }
    }

    const int row0 = ti * 16 + gID;
    const int row1 = row0 + 8;
    if constexpr (Dump) {
      if (tok0 < T) {
        if (row0 < vocab) dump[std::int64_t(tok0) * vocab + row0] = acc0;
        if (row1 < vocab) dump[std::int64_t(tok0) * vocab + row1] = acc2;
      }
      if (tok1 < T) {
        if (row0 < vocab) dump[std::int64_t(tok1) * vocab + row0] = acc1;
        if (row1 < vocab) dump[std::int64_t(tok1) * vocab + row1] = acc3;
      }
    }
    if constexpr (Sound) {
      // upper bounds (P + sum B_g + per-row constant), rounded up by a relative 1e-6
      const float ub0 = (acc0 + bb0 * 1.001f + c0row[tok0]) + 1.0e-6f * fabsf(acc0);
      const float ub2 = (acc2 + bb2 * 1.001f + c0row[tok0]) + 1.0e-6f * fabsf(acc2);
      const float ub1 = (acc1 + bb1 * 1.001f + c0row[tok1]) + 1.0e-6f * fabsf(acc1);
      const float ub3 = (acc3 + bb3 * 1.001f + c0row[tok1]) + 1.0e-6f * fabsf(acc3);
      auto ins = [](float a, float u, int id, float& s1, float& v1, int& i1, float& s2, float& v2, int& i2,
                    float& dm) {
        if (a > s1) { dm = fmaxf(dm, v2); s2 = s1; v2 = v1; i2 = i1; s1 = a; v1 = u; i1 = id; }
        else if (a > s2) { dm = fmaxf(dm, v2); s2 = a; v2 = u; i2 = id; }
        else dm = fmaxf(dm, u);
      };
      if (tok0 < T) {
        if (row0 < vocab) ins(acc0, ub0, row0, b1_s0, u1_0, b1_id0, b2_s0, u2_0, b2_id0, d_0);
        if (row1 < vocab) ins(acc2, ub2, row1, b1_s0, u1_0, b1_id0, b2_s0, u2_0, b2_id0, d_0);
      }
      if (tok1 < T) {
        if (row0 < vocab) ins(acc1, ub1, row0, b1_s1, u1_1, b1_id1, b2_s1, u2_1, b2_id1, d_1);
        if (row1 < vocab) ins(acc3, ub3, row1, b1_s1, u1_1, b1_id1, b2_s1, u2_1, b2_id1, d_1);
      }
    } else {
      if (tok0 < T) {
        if (row0 < vocab) {
          if (acc0 > b1_s0) { b2_s0 = b1_s0; b2_id0 = b1_id0; b1_s0 = acc0; b1_id0 = row0; }
          else if (acc0 > b2_s0) { b2_s0 = acc0; b2_id0 = row0; }
        }
        if (row1 < vocab) {
          if (acc2 > b1_s0) { b2_s0 = b1_s0; b2_id0 = b1_id0; b1_s0 = acc2; b1_id0 = row1; }
          else if (acc2 > b2_s0) { b2_s0 = acc2; b2_id0 = row1; }
        }
      }
      if (tok1 < T) {
        if (row0 < vocab) {
          if (acc1 > b1_s1) { b2_s1 = b1_s1; b2_id1 = b1_id1; b1_s1 = acc1; b1_id1 = row0; }
          else if (acc1 > b2_s1) { b2_s1 = acc1; b2_id1 = row0; }
        }
        if (row1 < vocab) {
          if (acc3 > b1_s1) { b2_s1 = b1_s1; b2_id1 = b1_id1; b1_s1 = acc3; b1_id1 = row1; }
          else if (acc3 > b2_s1) { b2_s1 = acc3; b2_id1 = row1; }
        }
      }
    }
  }

  const int slot = warp * 8 + gID;
  if (tok0 < T) {
    red_s1[tok0][slot]  = b1_s0;
    red_id1[tok0][slot] = b1_id0;
    red_s2[tok0][slot]  = b2_s0;
    red_id2[tok0][slot] = b2_id0;
    if constexpr (Sound) { red_u1[tok0][slot] = u1_0; red_u2[tok0][slot] = u2_0; red_d[tok0][slot] = d_0; }
  }
  if (tok1 < T) {
    red_s1[tok1][slot]  = b1_s1;
    red_id1[tok1][slot] = b1_id1;
    red_s2[tok1][slot]  = b2_s1;
    red_id2[tok1][slot] = b2_id1;
    if constexpr (Sound) { red_u1[tok1][slot] = u1_1; red_u2[tok1][slot] = u2_1; red_d[tok1][slot] = d_1; }
  }
  __syncthreads();

  if (tid < T) {
    const int tc = tid;
    if constexpr (TopPerCta == 2) {
      float c1_s = -INFINITY, c2_s = -INFINITY;
      std::int32_t c1_id = tile_start * 16, c2_id = tile_start * 16;
      for (int i = 0; i < 64; ++i) {
        const float s1 = red_s1[tc][i];
        const std::int32_t i1 = red_id1[tc][i];
        if (s1 > c1_s) { c2_s = c1_s; c2_id = c1_id; c1_s = s1; c1_id = i1; }
        else if (s1 > c2_s) { c2_s = s1; c2_id = i1; }
        const float s2 = red_s2[tc][i];
        const std::int32_t i2 = red_id2[tc][i];
        if (s2 > c1_s) { c2_s = c1_s; c2_id = c1_id; c1_s = s2; c1_id = i2; }
        else if (s2 > c2_s) { c2_s = s2; c2_id = i2; }
      }
      scratch->screen_ids[tc][int(blockIdx.x) * 2 + 0] = c1_id;
      scratch->screen_ids[tc][int(blockIdx.x) * 2 + 1] = c2_id;
      // Every dropped token's proxy score is <= some reduction entry that was not kept (a lane drops
      // only tokens below its own second best), so the best unkept entry bounds this CTA's dropped set.
      float bmax = -INFINITY;
      for (int i = 0; i < 64; ++i) {
        if constexpr (Sound) {
          // a kept entry's own bound is not needed (it is scored exactly); everything else is dropped
          if (red_id1[tc][i] != c1_id && red_id1[tc][i] != c2_id) bmax = fmaxf(bmax, red_u1[tc][i]);
          if (red_id2[tc][i] != c1_id && red_id2[tc][i] != c2_id) bmax = fmaxf(bmax, red_u2[tc][i]);
          bmax = fmaxf(bmax, red_d[tc][i]);
        } else {
          if (red_id1[tc][i] != c1_id && red_id1[tc][i] != c2_id) bmax = fmaxf(bmax, red_s1[tc][i]);
          if (red_id2[tc][i] != c1_id && red_id2[tc][i] != c2_id) bmax = fmaxf(bmax, red_s2[tc][i]);
        }
      }
      const std::uint32_t bk = kernels::ordered_score_bits(bmax);
      if constexpr (!Dump) scratch->cta_bound[tc][blockIdx.x] = bmax;
      if constexpr (!Dump) atomicMax(&scratch->screen_bound[tc], bk);
      atomicMax(&scratch->screen_bound_probe[tc], bk);
    } else {
      float cs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
      std::int32_t ci[4] = {-1, -1, -1, -1};
      auto insert = [&](float sc, std::int32_t id) {
        if (id < 0 || !(sc > cs[3])) return;
        for (int k = 0; k < 4; ++k) {
          if (ci[k] == id) return;
        }
        if (sc > cs[0]) {
          cs[3] = cs[2]; ci[3] = ci[2];
          cs[2] = cs[1]; ci[2] = ci[1];
          cs[1] = cs[0]; ci[1] = ci[0];
          cs[0] = sc;    ci[0] = id;
        } else if (sc > cs[1]) {
          cs[3] = cs[2]; ci[3] = ci[2];
          cs[2] = cs[1]; ci[2] = ci[1];
          cs[1] = sc;    ci[1] = id;
        } else if (sc > cs[2]) {
          cs[3] = cs[2]; ci[3] = ci[2];
          cs[2] = sc;    ci[2] = id;
        } else {
          cs[3] = sc;    ci[3] = id;
        }
      };
      for (int i = 0; i < 64; ++i) {
        insert(red_s1[tc][i], red_id1[tc][i]);
        insert(red_s2[tc][i], red_id2[tc][i]);
      }
      const int base = int(blockIdx.x) * 4;
      for (int k = 0; k < 4; ++k) scratch->screen_ids[tc][base + k] = ci[k];
      float bmax = -INFINITY;
      for (int i = 0; i < 64; ++i) {
        const std::int32_t i1 = red_id1[tc][i], i2 = red_id2[tc][i];
        if constexpr (Sound) {
          if (i1 != ci[0] && i1 != ci[1] && i1 != ci[2] && i1 != ci[3]) bmax = fmaxf(bmax, red_u1[tc][i]);
          if (i2 != ci[0] && i2 != ci[1] && i2 != ci[2] && i2 != ci[3]) bmax = fmaxf(bmax, red_u2[tc][i]);
          bmax = fmaxf(bmax, red_d[tc][i]);
        } else {
          if (i1 != ci[0] && i1 != ci[1] && i1 != ci[2] && i1 != ci[3]) bmax = fmaxf(bmax, red_s1[tc][i]);
          if (i2 != ci[0] && i2 != ci[1] && i2 != ci[2] && i2 != ci[3]) bmax = fmaxf(bmax, red_s2[tc][i]);
        }
      }
      const std::uint32_t bk = kernels::ordered_score_bits(bmax);
      if constexpr (!Dump) scratch->cta_bound[tc][blockIdx.x] = bmax;
      if constexpr (!Dump) atomicMax(&scratch->screen_bound[tc], bk);
      atomicMax(&scratch->screen_bound_probe[tc], bk);
    }
  }
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// Greedy bookkeeping once out->target[0..T) holds every row's argmax (T = 1: decode, else verify).
template <int T>
__device__ __forceinline__ void finalize_greedy(const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                                                kernels::GdnStepControl* gdn_control,
                                                const kernels::SamplingConfig* config,
                                                std::int32_t do_mtp_transition) {
  if constexpr (T == 1) {
    const int32_t picked = __ldcg(&out->target[0]);
    out->licensed[0]    = picked;
    out->licensed_count = 1;
    out->accepted       = 0;
    out->anchor         = picked;
    out->length         = in->length + 1;
    if (config->token_counts != nullptr) atomicAdd(&config->token_counts[picked], 1);
    if (do_mtp_transition) {
      const int32_t p0 = in->positions[0];
      scratch->alignment_ids[0] = picked;
      scratch->bridge_pos = p0;
#pragma unroll
      for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + 1 + j;
    }
  } else {
    const int32_t k = T - 1;
    int32_t extent = in->k;
    if (extent < 0) extent = 0;
    if (extent > k) extent = k;
    int32_t a = 0;
    while (a < extent && __ldcg(&out->target[a]) == in->drafts[a]) ++a;
    const int32_t terminal = __ldcg(&out->target[a]);
    for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
    for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
    out->licensed[a] = terminal;
    const int32_t produced = a + 1;
    out->licensed_count = produced;
    out->accepted       = a;
    out->anchor         = terminal;
    out->length         = in->length + produced;
    if (config->token_counts != nullptr) {
      for (int32_t i = 0; i < produced; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
    }
    gdn_control->commit = produced;
    if (do_mtp_transition) {
      const int32_t p0 = in->positions[0];
      for (int32_t j = 0; j < T; ++j) scratch->alignment_ids[j] = j < a ? in->tokens[j + 1] : terminal;
      scratch->bridge_pos = p0 + a;
#pragma unroll
      for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
    }
  }
}

// NCands: screen candidates per row (kScreenCands = top-2 per stage-1 CTA, kScreenSampledCands =
// top-4). Inject: also score the verify drafts as candidates of every row. Injection makes a row's
// argmax depend on the drafts offered (a draft the screen missed can win only when it is offered), so
// greedy text depends on the verify width; PICKLE_GREEDY_NO_INJECT=1 turns it off (sup-greedy-width).
template <int T, int NCands = kScreenCands, bool Inject = true, bool Fallback = false>
__launch_bounds__(256) __global__
    void screen_fp8_stage2_greedy_kernel(const __nv_bfloat16* __restrict__ mix,
                                         const std::uint8_t* __restrict__ lm_codes,
                                         const __nv_bfloat16* __restrict__ lm_scales,
                                         const StepInDev* __restrict__ in,
                                         StepOutDev* __restrict__ out,
                                         StepScratch* __restrict__ scratch,
                                         kernels::GdnStepControl* __restrict__ gdn_control,
                                         const kernels::SamplingConfig* __restrict__ config,
                                         std::int32_t do_mtp_transition, float fb_delta = 0.0f) {
  __shared__ unsigned long long warp_keys[8];
  kernels::pdl_wait();
  kernels::pdl_trigger();
  mix = kernels::pdl_coherent(mix);
  in  = kernels::pdl_coherent(in);

  const int col  = int(blockIdx.y);
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int r    = int(blockIdx.x) * 8 + warp;

  std::int32_t tok = -1;
  if (r < NCands) {
    tok = scratch->screen_ids[col][r];
  } else if constexpr (T > 1 && Inject) {
    const int d = r - NCands;
    if (d < T - 1) tok = in->drafts[d];
  }

  unsigned long long my_key = 0ull;
  if (tok >= 0) {
    const std::uint8_t* wrow = lm_codes + std::int64_t(tok) * kHidden;
    const __nv_bfloat16* xrow = mix + std::int64_t(col) * kHidden;
    const float scale = __bfloat162float(lm_scales[tok]);
    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int offset = (c * 32 + lane) * 16;
      const uint4 wq   = __ldg(reinterpret_cast<const uint4*>(wrow + offset));
      const uint4 xv0  = *reinterpret_cast<const uint4*>(xrow + offset);
      const uint4 xv1  = *reinterpret_cast<const uint4*>(xrow + offset + 8);
      const auto* xb0  = reinterpret_cast<const __nv_bfloat16*>(&xv0);
      const auto* xb1  = reinterpret_cast<const __nv_bfloat16*>(&xv1);
      const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        const __nv_bfloat16* xb = (i < 2) ? (xb0 + i * 4) : (xb1 + (i - 2) * 4);
        acc = fmaf(a.x, __bfloat162float(xb[0]), acc);
        acc = fmaf(a.y, __bfloat162float(xb[1]), acc);
        acc = fmaf(b.x, __bfloat162float(xb[2]), acc);
        acc = fmaf(b.y, __bfloat162float(xb[3]), acc);
      }
    }
    const float logit = warp_sum_32(acc) * scale;
    if (lane == 0) my_key = kernels::score_id_order_key(logit, tok);
  }

  if (lane == 0) warp_keys[warp] = my_key;
  __syncthreads();

  if (threadIdx.x != 0) return;
  unsigned long long best = warp_keys[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    if (warp_keys[w] > best) best = warp_keys[w];
  }

  atomicMax(&scratch->argmax_key[col], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[col], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[col], 0ull);
    scratch->argmax_done[col] = 0;
    const int32_t picked = kernels::id_from_order_key(win);
    if constexpr (Fallback) {
      // Exact fallback: the winner must beat every dropped token's proxy bound by fb_delta (the proxy's
      // error margin); otherwise the row is rescored over the whole vocabulary (greedy_fallback_kernel).
      const float win_s       = kernels::score_from_order_key(win);
      const std::uint32_t bk  = __ldcg(&scratch->screen_bound[col]);
      const float bound       = bk ? kernels::score_from_order_key(std::uint64_t(bk) << 32) : -INFINITY;
      out->target[col]        = picked;
      scratch->win_key[col]   = win;
      scratch->fire[col]      = (win_s > bound + fb_delta) ? 0 : 1;  // strict: a tie must rescore
      return;
    }
    if constexpr (T == 1) {
      out->licensed[0]    = picked;
      out->licensed_count = 1;
      out->accepted       = 0;
      out->anchor         = picked;
      out->length         = in->length + 1;
      if (config->token_counts != nullptr) atomicAdd(&config->token_counts[picked], 1);
      if (do_mtp_transition) {
        const int32_t p0 = in->positions[0];
        scratch->alignment_ids[0] = picked;
        scratch->bridge_pos = p0;
#pragma unroll
        for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + 1 + j;
      }
    } else {
      out->target[col] = picked;
      __threadfence();
      if (atomicAdd(&scratch->accept_done, 1) + 1 == T) {
        __threadfence();
        scratch->accept_done = 0;
        const int32_t k = T - 1;
        int32_t extent = in->k;
        if (extent < 0) extent = 0;
        if (extent > k) extent = k;
        int32_t a = 0;
        while (a < extent && __ldcg(&out->target[a]) == in->drafts[a]) ++a;
        const int32_t terminal = __ldcg(&out->target[a]);
        for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
        for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
        out->licensed[a] = terminal;
        const int32_t produced = a + 1;
        out->licensed_count = produced;
        out->accepted       = a;
        out->anchor         = terminal;
        out->length         = in->length + produced;
        if (config->token_counts != nullptr) {
          for (int32_t i = 0; i < produced; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
        }
        gdn_control->commit = produced;
        if (do_mtp_transition) {
          const int32_t p0 = in->positions[0];
          for (int32_t j = 0; j < T; ++j) {
            scratch->alignment_ids[j] = j < a ? in->tokens[j + 1] : terminal;
          }
          scratch->bridge_pos = p0 + a;
#pragma unroll
          for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
        }
      }
    }
  }
}

constexpr int kFallbackCtas = 256;
constexpr int kRangeTilesMax = (15520 + kScreenCtas - 1) / kScreenCtas + 1;  // >= tiles of any CTA range
constexpr int kXStride = kHidden + 16;  // bf16 per smem row of x (padding against bank conflicts)

__device__ __forceinline__ int screen_tile_start(int cta, int total_tiles) {
  return static_cast<int>((std::int64_t(cta) * total_tiles) / kScreenCtas);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                                  std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                  std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// two FP8 E4M3 bytes -> packed bf16x2, exact (every E4M3 value is a bf16 value)
__device__ __forceinline__ std::uint32_t fp8x2_to_bf16x2(std::uint32_t two) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two & 0xffffu), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const std::uint32_t*>(&b);
}

// Exact rescore of the screen ranges that can still hold a row's argmax. A range b is rescored for row c
// when cta_bound[c][b] + fb_delta >= win[c] (with PICKLE_GREEDY_SOUND the bound is a proven upper bound and
// fb_delta = 0; PICKLE_GREEDY_FULL sets fb_delta = inf: every range, the full-vocabulary head). Rows after the
// first row that is certain (nothing to rescore) and mismatches its draft cannot change the step and are
// skipped. Each range is read ONCE for all its rows: one warp scores a 16-token tile against the T hidden rows
// with BF16 tensor-core MMA (FP8 -> BF16 is exact, products are exact in FP32, FP32 accumulation), so the
// cost is set by the distinct ranges, not ranges x rows. A row only takes scores from ranges flagged for that
// row, so its result depends on that row alone (width-independent).
// AllRanges = true (PICKLE_GREEDY_FULL): no screen ran before; every range is scored for every row, i.e. the
// argmax over the whole vocabulary of the FP8 head, exact by construction (no bound involved).
template <int T, bool AllRanges = false>
__launch_bounds__(256) __global__
    void greedy_fallback_kernel(const __nv_bfloat16* __restrict__ mix,
                                const std::uint8_t* __restrict__ lm_codes,
                                const __nv_bfloat16* __restrict__ lm_scales, std::int32_t vocab,
                                const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                StepScratch* __restrict__ scratch,
                                kernels::GdnStepControl* __restrict__ gdn_control,
                                const kernels::SamplingConfig* __restrict__ config,
                                std::int32_t do_mtp_transition, float fb_delta) {
  __shared__ __align__(16) __nv_bfloat16 xs[8][kXStride];
  __shared__ unsigned long long warp_best[8][8];
  __shared__ std::int16_t items[kScreenCtas];
  __shared__ std::uint8_t rmask[256];
  __shared__ std::uint8_t imask[kScreenCtas];
  __shared__ int warp_cnt[8];
  __shared__ int s_any;
  kernels::pdl_wait();
  kernels::pdl_trigger();
  mix = kernels::pdl_coherent(mix);
  in  = kernels::pdl_coherent(in);
  const int b = int(threadIdx.x);
  static_assert(kScreenCtas <= 256, "one thread per stage-1 CTA");
  rmask[b] = 0;
  int extent = 0;
  if constexpr (T > 1) {
    extent = in->k;
    if (extent < 0) extent = 0;
    if (extent > T - 1) extent = T - 1;
  }
  int last_col = 0;
  if constexpr (AllRanges) {
    last_col = T - 1;
    if (b < kScreenCtas) rmask[b] = std::uint8_t((1u << T) - 1u);
  }
  for (int c = 0; c < (AllRanges ? 0 : T); ++c) {
    last_col = c;
    const float w = kernels::score_from_order_key(__ldcg(&scratch->win_key[c]));
    const bool flag = b < kScreenCtas && !(__ldcg(&scratch->cta_bound[c][b]) + fb_delta < w);
    if (threadIdx.x == 0) s_any = 0;
    __syncthreads();
    if (flag) { rmask[b] |= std::uint8_t(1u << c); s_any = 1; }
    __syncthreads();
    const bool any = s_any != 0;
    __syncthreads();
    if (c >= extent) break;
    if (!any && __ldcg(&out->target[c]) != in->drafts[c]) break;
  }
  // compact the ranges with any flagged row (deterministic order: ballot prefix over b)
  const bool fl = rmask[b] != 0;
  const unsigned m = __ballot_sync(0xffffffffu, fl);
  const int wid = b >> 5, ln = b & 31;
  if (ln == 0) warp_cnt[wid] = __popc(m);
  __syncthreads();
  int off = 0;
  for (int i = 0; i < wid; ++i) off += warp_cnt[i];
  if (fl) {
    const int pos = off + __popc(m & ((1u << ln) - 1u));
    items[pos] = std::int16_t(b);
    imask[pos] = rmask[b];
  }
  int L = 0;
  for (int i = 0; i < 8; ++i) L += warp_cnt[i];
  if (L == 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      out->fb_rows = 0;
      for (int c = 0; c < kStepMaxTokens; ++c) { scratch->screen_bound[c] = 0u; scratch->fire[c] = 0; }
      finalize_greedy<T>(in, out, scratch, gdn_control, config, do_mtp_transition);
    }
    return;
  }
  // x rows 0..T-1 to shared memory (BF16, unchanged), rows T..7 zero
  for (int i = int(threadIdx.x); i < 8 * (kHidden / 8); i += 256) {
    const int r = i / (kHidden / 8), k8 = (i % (kHidden / 8)) * 8;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r < T) v = *reinterpret_cast<const uint4*>(mix + std::int64_t(r) * kHidden + k8);
    *reinterpret_cast<uint4*>(&xs[r][k8]) = v;
  }
  __syncthreads();
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int gID  = lane >> 2;
  const int t    = lane & 3;
  const int n0 = 2 * t, n1 = 2 * t + 1;  // the two rows (columns) this lane's accumulators hold
  unsigned long long best0 = 0ull, best1 = 0ull;
  const int total_tiles = (vocab + 15) / 16;
  const int gw = int(blockIdx.x) * 8 + warp;
  for (int u = gw; u < L * kRangeTilesMax; u += int(gridDim.x) * 8) {
    const int it = u / kRangeTilesMax;
    const int rb = items[it];
    const unsigned msk = imask[it];
    const int ti = screen_tile_start(rb, total_tiles) + u % kRangeTilesMax;
    if (ti >= screen_tile_start(rb + 1, total_tiles)) continue;
    const int r0 = ti * 16 + gID, r1 = r0 + 8;
    const std::uint8_t* w0 = lm_codes + std::int64_t(min(r0, vocab - 1)) * kHidden + 16 * t;
    const std::uint8_t* w1 = lm_codes + std::int64_t(min(r1, vocab - 1)) * kHidden + 16 * t;
    const __nv_bfloat16* xr = &xs[gID][16 * t];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
    for (int kb = 0; kb < kHidden / 64; ++kb) {
      const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(w0 + kb * 64));
      const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(w1 + kb * 64));
      const uint4 xa = *reinterpret_cast<const uint4*>(xr + kb * 64);
      const uint4 xb = *reinterpret_cast<const uint4*>(xr + kb * 64 + 8);
      const std::uint32_t qa[4] = {q0.x, q0.y, q0.z, q0.w};
      const std::uint32_t qb[4] = {q1.x, q1.y, q1.z, q1.w};
      const std::uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // logical k {2t,2t+1} <-> physical 16t+4j+{0,1}; {2t+8,2t+9} <-> 16t+4j+{2,3} (same map for A and B)
        mma_bf16_m16n8k16(d, fp8x2_to_bf16x2(qa[j]), fp8x2_to_bf16x2(qb[j]), fp8x2_to_bf16x2(qa[j] >> 16),
                          fp8x2_to_bf16x2(qb[j] >> 16), xw[2 * j], xw[2 * j + 1]);
      }
    }
    const float s0 = r0 < vocab ? __bfloat162float(lm_scales[r0]) : 0.f;
    const float s1 = r1 < vocab ? __bfloat162float(lm_scales[r1]) : 0.f;
    if (n0 <= last_col && ((msk >> n0) & 1u)) {
      if (r0 < vocab) { const auto k = kernels::score_id_order_key(d[0] * s0, r0); best0 = k > best0 ? k : best0; }
      if (r1 < vocab) { const auto k = kernels::score_id_order_key(d[2] * s1, r1); best0 = k > best0 ? k : best0; }
    }
    if (n1 <= last_col && ((msk >> n1) & 1u)) {
      if (r0 < vocab) { const auto k = kernels::score_id_order_key(d[1] * s0, r0); best1 = k > best1 ? k : best1; }
      if (r1 < vocab) { const auto k = kernels::score_id_order_key(d[3] * s1, r1); best1 = k > best1 ? k : best1; }
    }
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    const unsigned long long a0 = __shfl_xor_sync(0xffffffffu, best0, o);
    const unsigned long long a1 = __shfl_xor_sync(0xffffffffu, best1, o);
    best0 = a0 > best0 ? a0 : best0;
    best1 = a1 > best1 ? a1 : best1;
  }
  if (lane < 4) { warp_best[warp][n0] = best0; warp_best[warp][n1] = best1; }
  __syncthreads();
  if (threadIdx.x != 0) return;
  for (int c = 0; c <= last_col; ++c) {
    unsigned long long bb = warp_best[0][c];
    for (int w = 1; w < 8; ++w) bb = warp_best[w][c] > bb ? warp_best[w][c] : bb;
    if (bb) atomicMax(&scratch->argmax_key[c], bb);
  }
  __threadfence();
  if (atomicAdd(&scratch->fb_done, 1) + 1 == int32_t(gridDim.x)) {
    __threadfence();
    scratch->fb_done = 0;
    for (int c = 0; c < T; ++c) {
      const unsigned long long r = atomicExch(&scratch->argmax_key[c], 0ull);
      const unsigned long long w = AllRanges ? 0ull : __ldcg(&scratch->win_key[c]);
      if (c <= last_col) out->target[c] = kernels::id_from_order_key(r > w ? r : w);
    }
    out->fb_rows = L;      // distinct CTA ranges (~1461 tokens each) rescored this step
    for (int c = 0; c < kStepMaxTokens; ++c) scratch->screen_bound[c] = 0u;
    __threadfence();
    finalize_greedy<T>(in, out, scratch, gdn_control, config, do_mtp_transition);
  }
}

template <int T>
void launch_screened(const __nv_bfloat16* mix, const std::uint8_t* q2_codes,
                     const std::uint16_t* q2_scales, const std::uint8_t* lm_codes,
                     const __nv_bfloat16* lm_scales, std::int32_t vocab, const StepInDev* in,
                     StepOutDev* out, StepScratch* scratch, kernels::GdnStepControl* gdn_control,
                     const kernels::SamplingConfig* config, bool do_mtp_transition,
                     cudaStream_t s) {
  // PICKLE_GREEDY_NO_INJECT=1: the drafts are not extra candidates (width-invariant argmax).
  // PICKLE_SCREEN_TOP4=1: keep the top-4 proxy scores per stage-1 CTA instead of the top-2.
  static const bool kNoInject = [] {
    const char* v = std::getenv("PICKLE_GREEDY_NO_INJECT");
    return v != nullptr && std::atoi(v) != 0;
  }();
  static const bool kTop4 = [] {
    const char* v = std::getenv("PICKLE_SCREEN_TOP4");
    return v != nullptr && std::atoi(v) != 0;
  }();
  const auto* q2c = reinterpret_cast<const uint2*>(q2_codes);
  const auto* q2s = reinterpret_cast<const std::uint32_t*>(q2_scales);
  const int32_t mtp = do_mtp_transition ? 1 : 0;
  // PICKLE_GREEDY_FULL=1: the full FP8 head in one kernel (tensor-core MMA over all 248,320 rows, every row
  // of the step at once), no screen: the exact argmax by construction. Reads the 509 MB head per step.
  static const bool kFullHead = [] {
    const char* v = std::getenv("PICKLE_GREEDY_FULL");
    return v != nullptr && std::atoi(v) != 0;
  }();
  if (kFullHead) {
    CUDA_CHECK(kernels::pdl_launch(greedy_fallback_kernel<T, true>, dim3(kFallbackCtas * 2), dim3(256), 0, s,
                                   mix, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, mtp,
                                   INFINITY));
    return;
  }
  // PICKLE_GREEDY_SOUND=1: the dropped-token bound is a proven upper bound on the exact logit (see the
  // stage-1 comment), the margin is 0: exact by construction.
  static const bool kSound = [] {
    const char* v = std::getenv("PICKLE_GREEDY_SOUND");
    return v != nullptr && std::atoi(v) != 0;
  }();
  if (kSound && kTop4) {
    CUDA_CHECK(kernels::pdl_launch(screen_q2_stage1_mma_kernel<T, 4, false, true>, dim3(kScreenCtas),
                                   dim3(256), 0, s, mix, q2c, q2s, vocab, scratch, static_cast<float*>(nullptr)));
  } else if (kSound) {
    CUDA_CHECK(kernels::pdl_launch(screen_q2_stage1_mma_kernel<T, 2, false, true>, dim3(kScreenCtas),
                                   dim3(256), 0, s, mix, q2c, q2s, vocab, scratch, static_cast<float*>(nullptr)));
  } else if (kTop4) {
    CUDA_CHECK(kernels::pdl_launch(screen_q2_stage1_mma_kernel<T, 4>, dim3(kScreenCtas), dim3(256), 0,
                                   s, mix, q2c, q2s, vocab, scratch, static_cast<float*>(nullptr)));
  } else {
    CUDA_CHECK(kernels::pdl_launch(screen_q2_stage1_mma_kernel<T>, dim3(kScreenCtas), dim3(256), 0, s,
                                   mix, q2c, q2s, vocab, scratch, static_cast<float*>(nullptr)));
  }
  constexpr int kCta2 = (kScreenCands + kStepMaxTokens + 7) / 8;
  constexpr int kCta4 = (kScreenSampledCands + kStepMaxTokens + 7) / 8;
  // PICKLE_GREEDY_EXACT=1: rescore the screen ranges whose dropped-token bound comes within
  // PICKLE_GREEDY_EXACT_DELTA (default 10) logits of the winner. EMPIRICAL: exact only while the proxy
  // under-estimates no token by more than DELTA (largest error seen: 6.6). PICKLE_GREEDY_SOUND=1 uses the
  // proven bound with margin 0 instead (exact, but the bound is ~120 logits wide: it rescores ~every range).
  static const bool kExact = [] {
    const char* v = std::getenv("PICKLE_GREEDY_EXACT");
    return kSound || (v != nullptr && std::atoi(v) != 0);
  }();
  static const float kDelta = [] {
    if (kSound) return 0.0f;
    const char* v = std::getenv("PICKLE_GREEDY_EXACT_DELTA");
    return (v != nullptr && *v) ? float(std::atof(v)) : 10.0f;
  }();
  if (kExact) {
    if (kTop4) {
      CUDA_CHECK(kernels::pdl_launch(screen_fp8_stage2_greedy_kernel<T, kScreenSampledCands, true, true>,
                                     dim3(kCta4, T), dim3(256), 0, s, mix, lm_codes, lm_scales, in, out,
                                     scratch, gdn_control, config, mtp, kDelta));
    } else {
      CUDA_CHECK(kernels::pdl_launch(screen_fp8_stage2_greedy_kernel<T, kScreenCands, true, true>,
                                     dim3(kCta2, T), dim3(256), 0, s, mix, lm_codes, lm_scales, in, out,
                                     scratch, gdn_control, config, mtp, kDelta));
    }
    CUDA_CHECK(kernels::pdl_launch(greedy_fallback_kernel<T>, dim3(kFallbackCtas), dim3(256), 0, s, mix,
                                   lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, mtp,
                                   kDelta));
    return;
  }
  if (kTop4 && kNoInject) {
    CUDA_CHECK(kernels::pdl_launch(screen_fp8_stage2_greedy_kernel<T, kScreenSampledCands, false>,
                                   dim3(kCta4, T), dim3(256), 0, s, mix, lm_codes, lm_scales, in, out,
                                   scratch, gdn_control, config, mtp, 0.0f));
  } else if (kTop4) {
    CUDA_CHECK(kernels::pdl_launch(screen_fp8_stage2_greedy_kernel<T, kScreenSampledCands, true>,
                                   dim3(kCta4, T), dim3(256), 0, s, mix, lm_codes, lm_scales, in, out,
                                   scratch, gdn_control, config, mtp, 0.0f));
  } else if (kNoInject) {
    CUDA_CHECK(kernels::pdl_launch(screen_fp8_stage2_greedy_kernel<T, kScreenCands, false>,
                                   dim3(kCta2, T), dim3(256), 0, s, mix, lm_codes, lm_scales, in, out,
                                   scratch, gdn_control, config, mtp, 0.0f));
  } else {
    CUDA_CHECK(kernels::pdl_launch(screen_fp8_stage2_greedy_kernel<T>, dim3(kStage2Cta, T), dim3(256),
                                   0, s, mix, lm_codes, lm_scales, in, out, scratch, gdn_control,
                                   config, mtp, 0.0f));
  }
}

template <int T>
__launch_bounds__(256) __global__
    void screen_fp8_stage2_sampled_kernel(const __nv_bfloat16* __restrict__ mix,
                                          const std::uint8_t* __restrict__ lm_codes,
                                          const __nv_bfloat16* __restrict__ lm_scales,
                                          const StepInDev* __restrict__ in,
                                          StepScratch* __restrict__ scratch,
                                          const kernels::SamplingConfig* __restrict__ config,
                                          kernels::SamplingWorkspace workspace) {
  __shared__ unsigned long long tile_keys[16];
  kernels::pdl_wait();
  kernels::pdl_trigger();
  mix     = kernels::pdl_coherent(mix);
  in      = kernels::pdl_coherent(in);
  scratch = kernels::pdl_coherent(scratch);
  config  = kernels::pdl_coherent(config);

  const int col  = int(blockIdx.y);
  const int tile = int(blockIdx.x);
  if constexpr (T > 1) {
    int extent = in->k;
    if (extent < 0) extent = 0;
    if (extent > T - 1) extent = T - 1;
    if (col > extent) return;
  }
  if (tile == 0 && threadIdx.x == 0) {
    workspace.group_done[col] = 0;
    if (col == 0) *workspace.speculative_finalize_count = 0;
  }

  const kernels::SamplingConfig cfg = *config;
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const __nv_bfloat16* xrow = mix + std::int64_t(col) * kHidden;

#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int slot = warp * 2 + sub;
    const int r    = tile * 16 + slot;
    std::int32_t tok = -1;
    if (r < kScreenSampledCands) {
      tok = scratch->screen_ids[col][r];
    } else if constexpr (T > 1) {
      const int d = r - kScreenSampledCands;
      if (d < T - 1) {
        const std::int32_t cand = in->drafts[d];
        bool dup = false;
        for (int j = lane; j < kScreenSampledCands; j += 32) {
          if (scratch->screen_ids[col][j] == cand) dup = true;
        }
        if (lane < d && in->drafts[lane] == cand) dup = true;
        if (!__any_sync(0xffffffffu, dup)) tok = cand;
      }
    }

    unsigned long long my_key = 0ull;
    if (tok >= 0) {
      const std::uint8_t* wrow = lm_codes + std::int64_t(tok) * kHidden;
      const float scale        = __bfloat162float(lm_scales[tok]);
      float acc = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int offset = (c * 32 + lane) * 16;
        const uint4 wq   = __ldg(reinterpret_cast<const uint4*>(wrow + offset));
        const uint4 xv0  = *reinterpret_cast<const uint4*>(xrow + offset);
        const uint4 xv1  = *reinterpret_cast<const uint4*>(xrow + offset + 8);
        const auto* xb0  = reinterpret_cast<const __nv_bfloat16*>(&xv0);
        const auto* xb1  = reinterpret_cast<const __nv_bfloat16*>(&xv1);
        const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_fp8x2_e4m3 lo, hi;
          lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
          hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
          const float2 a = static_cast<float2>(lo);
          const float2 b = static_cast<float2>(hi);
          const __nv_bfloat16* xb = (i < 2) ? (xb0 + i * 4) : (xb1 + (i - 2) * 4);
          acc = fmaf(a.x, __bfloat162float(xb[0]), acc);
          acc = fmaf(a.y, __bfloat162float(xb[1]), acc);
          acc = fmaf(b.x, __bfloat162float(xb[2]), acc);
          acc = fmaf(b.y, __bfloat162float(xb[3]), acc);
        }
      }
      const float raw_logit = warp_sum_32(acc) * scale;
      if (lane == 0) {
        const float adj = kernels::sampling_adjusted_logit(
            raw_logit, tok, cfg, T > 1 ? in->drafts : nullptr, T > 1 ? col : 0);
        my_key = kernels::sampling_sort_key(adj, tok);
      }
    }
    if (lane == 0) tile_keys[slot] = my_key;
  }
  __syncthreads();

  if (warp == 0) {
    unsigned long long k = (lane < 16) ? tile_keys[lane] : 0ull;
    k = kernels::sampling_warp_sort32_desc(k, lane);
    if (lane < kernels::kSamplerCandidateCap) {
      workspace.partial_keys[kernels::sampling_partial_offset(workspace, col, tile, lane)] = k;
    }
  }
}

template <int T>
void launch_screened_sampled(const __nv_bfloat16* mix, const std::uint8_t* q2_codes,
                             const std::uint16_t* q2_scales, const std::uint8_t* lm_codes,
                             const __nv_bfloat16* lm_scales, std::int32_t vocab,
                             const StepInDev* in, StepScratch* scratch,
                             const kernels::SamplingConfig* config, void* sample_ws,
                             std::size_t sample_ws_bytes, cudaStream_t s) {
  const kernels::SamplingWorkspaceLayout layout = kernels::make_sampling_workspace_layout(vocab, T);
  if (sample_ws_bytes < layout.bytes) {
    throw std::invalid_argument("step_screened_lm_head_sampled_partial: workspace too small");
  }
  const kernels::SamplingWorkspace ws = layout.bind(sample_ws);
  CUDA_CHECK(kernels::pdl_launch(
      screen_q2_stage1_mma_kernel<T, 4>, dim3(kScreenCtas), dim3(256), 0, s, mix,
      reinterpret_cast<const uint2*>(q2_codes),
      reinterpret_cast<const std::uint32_t*>(q2_scales), vocab, scratch, static_cast<float*>(nullptr)));
  CUDA_CHECK(kernels::pdl_launch(
      screen_fp8_stage2_sampled_kernel<T>, dim3(kScreenSampledTiles, T), dim3(256), 0, s, mix,
      lm_codes, lm_scales, in, scratch, config, ws));
}

template <int T>
void launch_proxy_dump(const __nv_bfloat16* mix, const uint2* q2c, const std::uint32_t* q2s,
                       std::int32_t vocab, StepScratch* scratch, bool top4, float* proxy, cudaStream_t s) {
  if (top4) {
    screen_q2_stage1_mma_kernel<T, 4, true><<<kScreenCtas, 256, 0, s>>>(mix, q2c, q2s, vocab, scratch, proxy);
  } else {
    screen_q2_stage1_mma_kernel<T, 2, true><<<kScreenCtas, 256, 0, s>>>(mix, q2c, q2s, vocab, scratch, proxy);
  }
  CUDA_CHECK(cudaGetLastError());
}

// One CTA per row: where does the full head's top token t sit in the screen?
__global__ void screen_probe_kernel(const float* __restrict__ logits, const float* __restrict__ proxy,
                                    std::int32_t vocab, std::int32_t ncands, StepOutDev* __restrict__ out,
                                    StepScratch* __restrict__ scratch) {
  __shared__ int s_cnt_cta[256], s_cnt_glob[256], s_in[256];
  __shared__ float s_err[256];
  const int row = int(blockIdx.x);
  const float* lrow = logits + std::int64_t(row) * vocab;
  const float* prow = proxy + std::int64_t(row) * vocab;
  const int t = out->probe_id[row][0];
  const float top = lrow[t];
  const float pt = prow[t];
  const int total_tiles = (vocab + 15) / 16;
  const int ti = t / 16;
  int cta = int((std::int64_t(ti) * kScreenCtas) / total_tiles);
  // the stage-1 split: tile_start(c) = c * tiles / kScreenCtas; find c with start <= ti < next start
  while (cta > 0 && int((std::int64_t(cta) * total_tiles) / kScreenCtas) > ti) --cta;
  while (cta + 1 < kScreenCtas && int((std::int64_t(cta + 1) * total_tiles) / kScreenCtas) <= ti) ++cta;
  const int lo = int((std::int64_t(cta) * total_tiles) / kScreenCtas) * 16;
  const int hi = min(vocab, int((std::int64_t(cta + 1) * total_tiles) / kScreenCtas) * 16);
  int cc = 0, cg = 0, in = 0;
  float err = -INFINITY;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
    const float pv = prow[i];
    if (pv > pt) { ++cg; if (i >= lo && i < hi) ++cc; }
    if (lrow[i] >= top - 4.0f) err = fmaxf(err, lrow[i] - pv);
  }
  for (int i = threadIdx.x; i < ncands; i += blockDim.x) in |= scratch->screen_ids[row][i] == t;
  s_cnt_cta[threadIdx.x] = cc; s_cnt_glob[threadIdx.x] = cg; s_in[threadIdx.x] = in; s_err[threadIdx.x] = err;
  __syncthreads();
  for (int st = 128; st; st >>= 1) {
    if (int(threadIdx.x) < st) {
      s_cnt_cta[threadIdx.x] += s_cnt_cta[threadIdx.x + st];
      s_cnt_glob[threadIdx.x] += s_cnt_glob[threadIdx.x + st];
      s_in[threadIdx.x] |= s_in[threadIdx.x + st];
      s_err[threadIdx.x] = fmaxf(s_err[threadIdx.x], s_err[threadIdx.x + st]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const std::uint32_t bk = scratch->screen_bound_probe[row];
    scratch->screen_bound_probe[row] = 0u;
    out->probe_inset[row] = s_in[0];
    out->probe_rank_cta[row] = s_cnt_cta[0];
    out->probe_rank_glob[row] = s_cnt_glob[0];
    out->probe_proxy_t[row] = pt;
    out->probe_bound[row] = bk ? kernels::score_from_order_key(std::uint64_t(bk) << 32) : -INFINITY;
    out->probe_err[row] = s_err[0];
    out->probe_fire[row] = scratch->fire[row];
  }
}

}  // namespace

void step_screen_proxy_dump(const __nv_bfloat16* mix, int32_t T, const std::uint8_t* q2_codes,
                            const std::uint16_t* q2_scales, std::int32_t vocab, StepScratch* scratch,
                            bool top4, float* proxy, cudaStream_t s) {
  const auto* q2c = reinterpret_cast<const uint2*>(q2_codes);
  const auto* q2s = reinterpret_cast<const std::uint32_t*>(q2_scales);
  switch (T) {
    case 1: launch_proxy_dump<1>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 2: launch_proxy_dump<2>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 3: launch_proxy_dump<3>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 4: launch_proxy_dump<4>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 5: launch_proxy_dump<5>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 6: launch_proxy_dump<6>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 7: launch_proxy_dump<7>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    case 8: launch_proxy_dump<8>(mix, q2c, q2s, vocab, scratch, top4, proxy, s); break;
    default: throw std::invalid_argument("step_screen_proxy_dump: invalid T");
  }
}

void step_screen_probe(const float* logits, const float* proxy, int32_t rows, int32_t ncands,
                       StepOutDev* out, StepScratch* scratch, cudaStream_t s) {
  screen_probe_kernel<<<rows, 256, 0, s>>>(logits, proxy, dims::kVocab, ncands, out, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void build_lm_head_q2_proxy(const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                            std::int32_t rows, std::int32_t k, std::uint8_t* q2_codes,
                            std::uint16_t* q2_scales, cudaStream_t s) {
  if (k != kHidden) throw std::invalid_argument("build_lm_head_q2_proxy: unexpected hidden dim");
  const unsigned tiles = static_cast<unsigned>((rows + 15) / 16);
  build_lm_head_q2_proxy_kernel<<<tiles, 256, 0, s>>>(
      lm_codes, lm_scales, rows, reinterpret_cast<uint2*>(q2_codes),
      reinterpret_cast<std::uint32_t*>(q2_scales));
  CUDA_CHECK(cudaGetLastError());
}

void step_screened_lm_head_greedy_decode_1(const __nv_bfloat16* mix,
                                           const std::uint8_t* q2_codes,
                                           const std::uint16_t* q2_scales,
                                           const std::uint8_t* lm_codes,
                                           const __nv_bfloat16* lm_scales, std::int32_t vocab,
                                           const StepInDev* in, StepOutDev* out,
                                           StepScratch* scratch,
                                           const kernels::SamplingConfig* config,
                                           bool do_mtp_transition, cudaStream_t s) {
  launch_screened<1>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch,
                     nullptr, config, do_mtp_transition, s);
}

void step_screened_lm_head_greedy_verify_accept(
    const __nv_bfloat16* mix, std::int32_t T, const std::uint8_t* q2_codes,
    const std::uint16_t* q2_scales, const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
    std::int32_t vocab, const StepInDev* in, StepOutDev* out, StepScratch* scratch,
    kernels::GdnStepControl* gdn_control, const kernels::SamplingConfig* config,
    bool do_mtp_transition, cudaStream_t s) {
  switch (T) {
    case 2: launch_screened<2>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    case 3: launch_screened<3>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    case 4: launch_screened<4>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    case 5: launch_screened<5>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    case 6: launch_screened<6>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    case 7: launch_screened<7>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    case 8: launch_screened<8>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, out, scratch, gdn_control, config, do_mtp_transition, s); break;
    default: throw std::invalid_argument("step_screened_lm_head_greedy_verify_accept: invalid T");
  }
}

void step_screened_lm_head_sampled_partial(
    const __nv_bfloat16* mix, std::int32_t T, const std::uint8_t* q2_codes,
    const std::uint16_t* q2_scales, const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
    std::int32_t vocab, const StepInDev* in, StepScratch* scratch,
    const kernels::SamplingConfig* config, void* sample_ws, std::size_t sample_ws_bytes,
    cudaStream_t s) {
  switch (T) {
    case 1: launch_screened_sampled<1>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 2: launch_screened_sampled<2>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 3: launch_screened_sampled<3>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 4: launch_screened_sampled<4>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 5: launch_screened_sampled<5>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 6: launch_screened_sampled<6>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 7: launch_screened_sampled<7>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    case 8: launch_screened_sampled<8>(mix, q2_codes, q2_scales, lm_codes, lm_scales, vocab, in, scratch, config, sample_ws, sample_ws_bytes, s); break;
    default: throw std::invalid_argument("step_screened_lm_head_sampled_partial: invalid T");
  }
}

}  // namespace qwengine::model
