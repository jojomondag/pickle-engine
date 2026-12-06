// Screened NVFP4 proxy lm_head for decode widths. See head/screen.h for the layout contract.
//
// The quantizer and the proxy GEMM mirror src/kernels/moe/moe_prefill.cu (fp4_quantize_kernel
// with TERMS == 1 and fp4_gemm_kernel), so the E2M1/UE4M3 packing, the B_STRIDE=80 weight
// staging and the m16n8k64 block-scale MMA fragment mapping are the verified ones. The screen and
// the rescore are new; the rescore mainloop follows kernels/linear/fp8/fp8_gemv.cuh (exact E4M3
// decode -> FP32 FMA with the BF16 activation -> warp reduction -> one scale multiply).

#include "kernels/head/screen.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "model/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kK        = dims::kHidden;   // 2048 values per row
constexpr int kVocab    = dims::kVocab;    // 248320 vocabulary rows
constexpr int kCodeRow  = kK / 2;          // 1024 code bytes per quantized row
constexpr int kScaleRow = kK / 16;         // 128 UE4M3 block scales per row
constexpr int kRows     = kLmScreenRows;   // activation plane rows (decode width)
constexpr int kMaxCap   = kLmScreenMaxCap;
constexpr int kStride   = 1 + kMaxCap;     // I32 words per token in ws->cand

constexpr float kFp4Max = 6.0f * 448.0f;   // E2M1 range x UE4M3 scale range

// --------------------------------------------------------------------------------- quantize helpers

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u), __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

// UE4M3 scale of a block whose largest magnitude is `m` (in units of the row scale g), and the
// reciprocal of the scale that was actually stored.
__device__ __forceinline__ std::uint8_t fp4_block_scale(float m, float g, float inv_g, float& inv) {
    const __nv_fp8_storage_t sb =
        __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd    = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g  = sd * g;
    const float raw   = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    inv               = isfinite(raw) ? raw : 0.0f;
    return static_cast<std::uint8_t>(sb);
}

// Two floats -> one byte of E2M1 codes (round to nearest even, saturating): lo in the low nibble.
__device__ __forceinline__ std::uint32_t e2m1x2_from_f32(float lo, float hi) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c)
        : "f"(lo), "f"(hi));
    return c & 0xffu;
}

__device__ __forceinline__ void fp4_pack16(const float* x, float inv, std::uint32_t (&w)[2]) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j >> 2] |= e2m1x2_from_f32(x[2 * j] * inv, x[2 * j + 1] * inv) << (8 * (j & 3));
    }
}

// --------------------------------------------------------------------- 1) activation quantizer

constexpr int kBlocksPerLane = kK / 16 / 32;  // 4 blocks of 16 values per lane per row

// One warp per row, mirroring fp4_quantize_kernel<2048, false, 1>: row scale g = amax/(6*448),
// one UE4M3 scale per 16 values, codes at crow + kt * (KT/2) + 8 * sub with KT = 128.
// Rows beyond `rows` are zero-padded so the proxy GEMM's 16-row A plane is always defined.
__global__ void __launch_bounds__(256) screen_quantize_kernel(const __nv_bfloat16* mix,
                                                             std::int32_t rows,
                                                             std::uint8_t* act_codes,
                                                             std::uint8_t* act_scales,
                                                             float* act_gs) {
    pdl_trigger();
    const int pos  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (pos >= kRows) return;
    pdl_wait();  // `mix` comes from an earlier kernel of the step
    std::uint8_t* crow = act_codes + static_cast<std::size_t>(pos) * kCodeRow;
    std::uint8_t* srow = act_scales + static_cast<std::size_t>(pos) * kScaleRow;
    if (pos >= rows) {
        for (int i = lane; i < kCodeRow / 16; i += 32) {
            *reinterpret_cast<uint4*>(crow + i * 16) = make_uint4(0, 0, 0, 0);
        }
        for (int i = lane; i < kScaleRow / 4; i += 32) {
            *reinterpret_cast<std::uint32_t*>(srow + i * 4) = 0u;
        }
        if (lane == 0) act_gs[pos] = 0.0f;
        return;
    }

    const uint4* in = reinterpret_cast<const uint4*>(pdl_coherent(mix) +
                                                    static_cast<std::int64_t>(pos) * kK);
    float xv[kBlocksPerLane][16];
    float bm[kBlocksPerLane];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kBlocksPerLane; ++i) {
        const int b         = lane + 32 * i;
        const uint4 q0      = in[2 * b];
        const uint4 q1      = in[2 * b + 1];
        const std::uint32_t u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float m             = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[i][2 * j]     = bf_lo(u[j]);
            xv[i][2 * j + 1] = bf_hi(u[j]);
            m = fmaxf(m, fmaxf(fabsf(xv[i][2 * j]), fabsf(xv[i][2 * j + 1])));
        }
        bm[i] = m;
        amax  = fmaxf(amax, m);
    }
    amax         = warp_max(amax);
    const float g = amax * (1.0f / kFp4Max);
    if (lane == 0) act_gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g     = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

#pragma unroll
    for (int i = 0; i < kBlocksPerLane; ++i) {
        const int b      = lane + 32 * i;
        const int kt     = b >> 3, sub = b & 7;  // 128-value k-tile, 16-value block inside it
        float inv        = 0.0f;
        const std::uint8_t sb = fp4_block_scale(bm[i], g, inv_g, inv);
        std::uint32_t w[2];
        fp4_pack16(xv[i], inv, w);
        *reinterpret_cast<uint2*>(crow + kt * (kK / 32) + 8 * sub) = make_uint2(w[0], w[1]);
        srow[kt * (kK / 16 / 16) + sub] = sb;
    }
}

// ------------------------------------------------------------------------ 2) proxy build kernel

// One warp per vocabulary row: dequantize the FP8 codes with the row scale, take the row amax,
// and re-encode as NVFP4 at that row's own g (same layout as the activation plane).
__global__ void __launch_bounds__(256) proxy_build_kernel(const std::uint8_t* __restrict__ codes,
                                                         const __nv_bfloat16* __restrict__ scales,
                                                         std::int32_t n,
                                                         std::uint8_t* __restrict__ out_codes,
                                                         std::uint8_t* __restrict__ out_scales,
                                                         float* __restrict__ gs) {
    const int v    = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (v >= n) return;
    const uint4* in = reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(v) * kK);
    const float s   = __bfloat162float(scales[v]);

    float xv[kBlocksPerLane][16];
    float bm[kBlocksPerLane];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kBlocksPerLane; ++i) {
        const uint4 q             = in[lane + 32 * i];
        const std::uint32_t u[4]  = {q.x, q.y, q.z, q.w};
        float m                   = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 lo    = e4m3x2_to_float2(static_cast<std::uint16_t>(u[j] & 0xffffu));
            const float2 hi    = e4m3x2_to_float2(static_cast<std::uint16_t>(u[j] >> 16));
            xv[i][4 * j + 0]   = lo.x * s;
            xv[i][4 * j + 1]   = lo.y * s;
            xv[i][4 * j + 2]   = hi.x * s;
            xv[i][4 * j + 3]   = hi.y * s;
            m = fmaxf(m, fmaxf(fabsf(xv[i][4 * j + 0]), fabsf(xv[i][4 * j + 1])));
            m = fmaxf(m, fmaxf(fabsf(xv[i][4 * j + 2]), fabsf(xv[i][4 * j + 3])));
        }
        bm[i] = m;
        amax  = fmaxf(amax, m);
    }
    amax         = warp_max(amax);
    const float g = amax * (1.0f / kFp4Max);
    if (lane == 0) gs[v] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g     = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    std::uint8_t* crow = out_codes + static_cast<std::int64_t>(v) * kCodeRow;
    std::uint8_t* srow = out_scales + static_cast<std::int64_t>(v) * kScaleRow;
#pragma unroll
    for (int i = 0; i < kBlocksPerLane; ++i) {
        const int b      = lane + 32 * i;
        const int kt     = b >> 3, sub = b & 7;
        float inv        = 0.0f;
        const std::uint8_t sb = fp4_block_scale(bm[i], g, inv_g, inv);
        std::uint32_t w[2];
        fp4_pack16(xv[i], inv, w);
        *reinterpret_cast<uint2*>(crow + kt * (kK / 32) + 8 * sub) = make_uint2(w[0], w[1]);
        srow[kt * (kK / 16 / 16) + sub] = sb;
    }
}

// --------------------------------------------------------------------------- 3) proxy GEMM

constexpr int kTn      = 128;             // weight rows per CTA (8 warps x 16 rows)
constexpr int kKt      = 128;             // values per pipeline stage (two m16n8k64 steps)
constexpr int kStages  = 8;               // cp.async pipeline depth
constexpr int kNkt     = kK / kKt;        // 16 stages
constexpr int kBStride = 80;              // smem bytes per weight row and stage (moe_prefill)
constexpr int kBStage  = kTn * kBStride;  // 10240
constexpr int kACodes  = kRows * kCodeRow;    // A plane code bytes, staged once (16384)
constexpr int kAScales = kRows * kScaleRow;   // A plane scale bytes, staged once (2048)
constexpr int kOffAsc  = kACodes;
constexpr int kOffB    = kACodes + kAScales;
constexpr int kSmem    = kOffB + kStages * kBStage;  // 100352

static_assert(kK % kKt == 0, "K must hold whole 128-value stages");
static_assert(kVocab % kTn == 0, "vocabulary must hold whole CTA tiles");
static_assert(kKt % 64 == 0 && kKt / 64 == kKt / 64, "128-value stage = two m16n8k64 steps");
static_assert(kSmem <= 101376, "proxy GEMM shared memory budget");

// A-plane swizzle inside a 64-byte smem row: the four 16-byte chunks rotate with rr >> 1.
__device__ __forceinline__ int swz4(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

// c += A (16 rows x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same).
__device__ __forceinline__ void mma_fp4(float* c, const std::uint32_t* a, std::uint32_t b0,
                                        std::uint32_t b1, std::uint32_t sfa, std::uint32_t sfb) {
    constexpr std::uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId),
          "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

// One CTA = TN = 128 weight rows x the whole M = 16 activation plane, K = 2048 in 16 stages of 128
// values. 8 warps x 16 rows each (two n8 tiles), the moe_prefill_fp4 mapping:
//   smem A: [16 rows][1024 code bytes, 16-byte chunks swizzled per 64-byte stage row]
//           then [16 rows][128 scale bytes] (stage kt owns bytes kt*8 .. kt*8+7)
//   smem B: [128 rows][80 B] = 8 pad | 4 scales (k 0..63) | 4 scales (k 64..127) | 32 | 32 codes
__global__ void __launch_bounds__(256, 1)
screen_proxy_gemm_kernel(const std::uint8_t* __restrict__ a_codes,
                         const std::uint8_t* __restrict__ a_scales, const float* __restrict__ a_gs,
                         const std::uint8_t* __restrict__ w_codes,
                         const std::uint8_t* __restrict__ w_scales, const float* __restrict__ w_gs,
                         std::int32_t rows, float* __restrict__ logits) {
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;

    const int n0                   = static_cast<int>(blockIdx.x) * kTn;
    const std::uint8_t* code_tile  = w_codes + static_cast<std::int64_t>(n0) * kCodeRow;
    const std::uint8_t* scale_tile = w_scales + static_cast<std::int64_t>(n0) * kScaleRow;

    // Weight rows: two threads per row, one 64-value group (4 scales + 32 codes) each.
    const auto load_stage = [&](int kt) {
        unsigned char* bs      = smem + kOffB + (kt % kStages) * kBStage;
        const int row = tid >> 1, part = tid & 1;
        const std::uint8_t* cs =
            code_tile + static_cast<std::int64_t>(row) * kCodeRow + kt * (kKt / 2) + part * 32;
        unsigned char* d = bs + row * kBStride;
        cp_async<16, Cache::cg>(d + 16 + 32 * part, cs);
        cp_async<16, Cache::cg>(d + 32 + 32 * part, cs + 16);
        cp_async<4>(d + 8 + 4 * part,
                    scale_tile + static_cast<std::int64_t>(row) * kScaleRow + kt * (kKt / 16) +
                        part * 4);
    };

    pdl_trigger();
    // The proxy is immutable for the whole step: its first stages are requested before the wait.
#pragma unroll
    for (int j = 0; j < kStages - 1; ++j) {
        if (j < kNkt) load_stage(j);
        cp_commit();
    }
    pdl_wait();  // the activation plane is written by the quantizer
    const std::uint8_t* ac  = pdl_coherent(a_codes);
    const std::uint8_t* asc = pdl_coherent(a_scales);
    const float* ags        = pdl_coherent(a_gs);
#pragma unroll
    for (int i = 0; i < kRows * (kCodeRow / 16) / 256; ++i) {
        const int id = tid + i * 256, r = id >> 6, q = id & 63;
        const uint4 val = *reinterpret_cast<const uint4*>(ac + static_cast<std::int64_t>(r) * kCodeRow +
                                                          q * 16);
        *reinterpret_cast<uint4*>(smem + r * kCodeRow + (q >> 2) * 64 +
                                  ((q & 3) ^ ((r >> 1) & 3)) * 16) = val;
    }
#pragma unroll
    for (int i = 0; i < kAScales / 4 / 256; ++i) {
        const int id = tid + i * 256, r = id >> 5, c = id & 31;
        *reinterpret_cast<std::uint32_t*>(smem + kOffAsc + r * kScaleRow + c * 4) =
            *reinterpret_cast<const std::uint32_t*>(asc + static_cast<std::int64_t>(r) * kScaleRow +
                                                    c * 4);
    }

    const int group  = lane >> 2, tig = lane & 3;
    const int a_row  = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col  = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    __syncthreads();  // A plane stores visible

#pragma unroll 1
    for (int kt = 0; kt < kNkt; ++kt) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (kt + kStages - 1 < kNkt) load_stage(kt + kStages - 1);
        cp_commit();
        const unsigned char* bs = smem + kOffB + (kt % kStages) * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            std::uint32_t b0[2], b1[2], sb[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const unsigned char* p = bs + (warp * 16 + nt * 8 + group) * kBStride;
                b0[nt] = *reinterpret_cast<const std::uint32_t*>(p + 16 + 32 * s + 4 * tig);
                b1[nt] = *reinterpret_cast<const std::uint32_t*>(p + 32 + 32 * s + 4 * tig);
                // Scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0.
                const std::uint32_t v =
                    *reinterpret_cast<const std::uint32_t*>(p + 8 + 4 * s) & 0x7f7f7f7fu;
                sb[nt] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
            const int row = a_row;
            std::uint32_t af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(smem + row * kCodeRow + kt * (kKt / 2) +
                                  swz4(row, s * 32 + a_col)));
            const std::uint32_t ascs = *reinterpret_cast<const std::uint32_t*>(
                smem + kOffAsc + sfa_row * kScaleRow + kt * (kKt / 16) + 4 * s);
            mma_fp4(acc[0], af, b0[0], b1[0], ascs, sb[0]);
            mma_fp4(acc[1], af, b0[1], b1[1], ascs, sb[1]);
        }
    }
    cp_wait<0>();

    // Epilogue: activation row scale x proxy row scale, then every t < rows, every column.
    float* out = pdl_coherent(logits);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = group + 8 * h;
        if (t >= rows) continue;
        const float gr      = ags[t];
        float* row          = out + static_cast<std::int64_t>(t) * kVocab;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int v  = n0 + warp * 16 + 2 * tig + 8 * r;
            const float fg = gr * __ldg(w_gs + v);
            const float2 pair = make_float2(acc[r][2 * h] * fg, acc[r][2 * h + 1] * fg);
            *reinterpret_cast<float2*>(row + v) = pair;
        }
    }
}

// ------------------------------------------------------------------------------- 4) candidate screen

constexpr int kScreenThreads = 512;  // 16 warps, one CTA per token
constexpr int kHistBuckets   = 64;

// One CTA per token: (1) block maximum of the proxy row; (2) a 64-bucket histogram of the window
// [max - delta, max] plus a top-down prefix, giving the bucket that holds the cap-th largest
// value; (3) collect the top-`cap` rows by proxy value (the boundary bucket fills up to the cap,
// arrival order inside it). Three row scans and O(1) reductions, so a wide delta costs the same
// as a narrow one — and the cap always keeps the highest-valued rows, never an arbitrary prefix.
__global__ void __launch_bounds__(kScreenThreads)
screen_topk_kernel(const float* __restrict__ logits, std::int32_t rows, std::int32_t cap,
                   float delta, std::int32_t* __restrict__ cand) {
    __shared__ float warp_val[kScreenThreads / 32];
    __shared__ unsigned int s_hist[kHistBuckets];
    __shared__ unsigned int s_n[2];
    __shared__ float s_thr0;
    __shared__ int s_bsel, s_above, s_fill;

    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= rows) return;
    pdl_wait();  // the proxy GEMM writes the row
    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(t) * kVocab;

    // (1) block maximum of the proxy row (strided, coalesced).
    float v = -CUDART_INF_F;
    for (int i = tid; i < kVocab; i += kScreenThreads) v = fmaxf(v, row[i]);
    v = warp_max(v);
    if ((tid & 31) == 0) warp_val[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float w = (tid < kScreenThreads / 32) ? warp_val[tid] : -CUDART_INF_F;
        w = warp_max(w);
        if (tid == 0) s_thr0 = w - delta;
    }
    __syncthreads();
    const float thr0   = s_thr0;
    const float bscale = static_cast<float>(kHistBuckets) / (delta > 0.0f ? delta : 1e-6f);

    // (2) histogram of the window; C(b) = rows in buckets >= b (non-increasing in b);
    // b_sel = #{C(b) >= cap} - 1, so rows above bucket b_sel number < cap and filling bucket
    // b_sel up to the cap completes the top-cap selection.
    if (tid < kHistBuckets) s_hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < kVocab; i += kScreenThreads) {
        const float x = row[i];
        if (x >= thr0) {
            int b = static_cast<int>((x - thr0) * bscale);
            atomicAdd(&s_hist[b >= kHistBuckets ? kHistBuckets - 1 : b], 1);
        }
    }
    __syncthreads();
    if (tid < kHistBuckets) {
        unsigned c = 0;
        for (int b = kHistBuckets - 1; b >= tid; --b) c += s_hist[b];
        unsigned n = (c >= static_cast<unsigned>(cap)) ? 1u : 0u;
        n += __shfl_down_sync(0xffffffffu, n, 16);
        n += __shfl_down_sync(0xffffffffu, n, 8);
        n += __shfl_down_sync(0xffffffffu, n, 4);
        n += __shfl_down_sync(0xffffffffu, n, 2);
        n += __shfl_down_sync(0xffffffffu, n, 1);
        if ((tid & 31) == 0) s_n[tid >> 5] = n;
    }
    __syncthreads();  // s_n[1] (written by tid 32) must be visible to tid 0
    if (tid == 0) {
        s_above = 0;
        s_fill  = 0;
        const unsigned total = s_n[0] + s_n[1];
        s_bsel = static_cast<int>(total) - 1;
    }
    __syncthreads();
    const int bsel = s_bsel;

    // (3a) collect everything strictly above the boundary bucket.
    std::int32_t* lst = cand + static_cast<std::int64_t>(t) * kStride;
    for (int i = tid; i < kVocab; i += kScreenThreads) {
        const float x = row[i];
        if (x < thr0) continue;
        int b = static_cast<int>((x - thr0) * bscale);
        if (b >= kHistBuckets) b = kHistBuckets - 1;
        if (b > bsel) lst[1 + atomicAdd(&s_above, 1)] = i;
    }
    __syncthreads();
    const std::int32_t above = s_above;
    // (3b) the boundary bucket, filling up to the cap.
    for (int i = tid; i < kVocab; i += kScreenThreads) {
        const float x = row[i];
        if (x < thr0) continue;
        int b = static_cast<int>((x - thr0) * bscale);
        if (b >= kHistBuckets) b = kHistBuckets - 1;
        if (b == bsel) {
            const std::int32_t pos = atomicAdd(&s_fill, 1);
            if (above + pos < cap) lst[1 + above + pos] = i;
        }
    }
    __syncthreads();
    if (tid == 0) {
        // list[0] = number of VALID entries (<= cap), never the raw qualifier count.
        const std::int32_t n = above + (s_fill < cap - above ? s_fill : cap - above);
        lst[0] = n;
    }
}

// ------------------------------------------------------------------------------- 5) exact rescore

constexpr int kRescoreWarps   = 8;
constexpr int kRescoreThreads = kRescoreWarps * 32;

// One warp per candidate (t, v): acc = sum_k float(mix[t][k]) * decode_fp8_e4m3x2(full.codes[v][k])
// with FP32 FMA, xor-tree reduction, then the exact FP8 row scale.
__global__ void __launch_bounds__(kRescoreThreads)
screen_rescore_kernel(const __nv_bfloat16* mix, const std::uint8_t* __restrict__ codes,
                      const __nv_bfloat16* __restrict__ scales, std::int32_t rows,
                      std::int32_t cap, const std::int32_t* __restrict__ cand,
                      float* __restrict__ logits) {
    pdl_trigger();
    const int slot = static_cast<int>(blockIdx.x) * kRescoreWarps + static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = slot / kMaxCap, j = slot % kMaxCap;
    if (t >= rows || j >= cap) return;
    pdl_wait();  // the screen writes the candidate list
    const std::int32_t* list = pdl_coherent(cand) + static_cast<std::int64_t>(t) * kStride;
    if (j >= list[0]) return;
    const int v = list[1 + j];

    const __nv_bfloat162* act =
        reinterpret_cast<const __nv_bfloat162*>(pdl_coherent(mix) + static_cast<std::int64_t>(t) * kK);
    const std::uint8_t* wc = codes + static_cast<std::int64_t>(v) * kK;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < kK / 128; ++kk) {
        const int base                    = kk * 128 + 4 * lane;
        const std::uint32_t word          = *reinterpret_cast<const std::uint32_t*>(wc + base);
        const uint2 packed                = *reinterpret_cast<const uint2*>(act + (base >> 1));
        const float2 w01 = e4m3x2_to_float2(static_cast<std::uint16_t>(word & 0xffffu));
        const float2 w23 = e4m3x2_to_float2(static_cast<std::uint16_t>(word >> 16));
        const float2 x01 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
        const float2 x23 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
        a0 = fmaf(w01.x, x01.x, a0);
        a1 = fmaf(w01.y, x01.y, a1);
        a2 = fmaf(w23.x, x23.x, a2);
        a3 = fmaf(w23.y, x23.y, a3);
    }
    const float acc = warp_sum(a0 + a1 + a2 + a3);
    if (lane == 0) {
        logits[static_cast<std::int64_t>(t) * kVocab + v] = acc * __bfloat162float(scales[v]);
    }
}

// ------------------------------------------------------------------------------- 6) clamp

constexpr int kClampThreads = 512;

// One CTA per token: bound = the minimum rescored candidate value, and every non-candidate column
// is clamped to it, so a consumer top-k scan can only be defeated by proxy noise inside the
// candidate set — never by an overestimated proxy value outside it. Membership comes from a
// kVocab-bit shared-memory bitmap (30.3 KiB) built from the candidate list.
__global__ void __launch_bounds__(kClampThreads)
screen_clamp_kernel(const std::int32_t* __restrict__ cand, std::int32_t rows,
                    float* __restrict__ logits) {
    __shared__ unsigned int bitmap[kVocab / 32];
    __shared__ float warp_min[kClampThreads / 32];
    __shared__ float s_bound;

    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= rows) return;
    pdl_wait();  // rescore writes the candidate values; the screen writes the list
    const std::int32_t* list = pdl_coherent(cand) + static_cast<std::int64_t>(t) * kStride;
    float* row               = pdl_coherent(logits) + static_cast<std::int64_t>(t) * kVocab;

    for (int i = tid; i < kVocab / 32; i += kClampThreads) bitmap[i] = 0;
    __syncthreads();

    // (1) minimum candidate value + membership bitmap.
    float v = CUDART_INF_F;
    const std::int32_t count = list[0];
    for (int j = tid; j < count; j += kClampThreads) {
        const std::int32_t id = list[1 + j];
        v                     = fminf(v, row[id]);
        atomicOr(&bitmap[id >> 5], 1u << (id & 31));
    }
    v = -warp_max(-v);
    if ((tid & 31) == 0) warp_min[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float w = (tid < kClampThreads / 32) ? warp_min[tid] : CUDART_INF_F;
        w       = -warp_max(-w);
        // nextafterf, not w - 1e-6: above |32| the 1e-6 rounds back to w and the clamped
        // non-candidates would tie the smallest candidate exactly (ties then break to the lowest
        // id). One step toward -inf is strictly below every candidate for any magnitude.
        if (tid == 0) s_bound = (count > 0) ? nextafterf(w, -CUDART_INF_F) : CUDART_INF_F;
    }
    __syncthreads();
    const float bound = s_bound;

    // (2) clamp the non-candidate columns below the candidate set.
    for (int i = tid; i < kVocab; i += kClampThreads) {
        if ((bitmap[i >> 5] >> (i & 31)) & 1u) continue;
        row[i] = fminf(row[i], bound);
    }
}

}  // namespace

// -------------------------------------------------------------------------------------- launchers

LmScreenWs make_lm_head_screen_workspace() {
    LmScreenWs ws;
    ws.act_codes  = DeviceBuffer(sizeof(std::uint8_t) * kRows * kCodeRow);
    ws.act_scales = DeviceBuffer(sizeof(std::uint8_t) * kRows * kScaleRow);
    ws.act_gs     = DeviceBuffer(sizeof(float) * kRows);
    ws.cand       = DeviceBuffer(sizeof(std::int32_t) * kRows * kStride);
    return ws;
}

void lm_head_proxy_build(const model::Fp8Weight& w, LmHeadProxy* out, cudaStream_t s) {
    if (w.codes == nullptr || w.scales == nullptr || w.n <= 0 || w.k != kK) {
        throw std::invalid_argument("lm_head_proxy_build: expected FP8 [n][2048] weights");
    }
    const std::int64_t n = w.n;
    const std::size_t codes  = align_up<256>(static_cast<std::size_t>(n) * kCodeRow);
    const std::size_t scales = align_up<256>(static_cast<std::size_t>(n) * kScaleRow);
    const std::size_t gs     = align_up<256>(sizeof(float) * static_cast<std::size_t>(n));
    out->buf                 = DeviceBuffer(codes + scales + gs);
    auto* base               = static_cast<std::uint8_t*>(out->buf.p);
    out->codes               = base;
    out->scales              = base + codes;
    out->gs = reinterpret_cast<const float*>(base + codes + scales);

    const int grid = static_cast<int>((n + 7) / 8);
    proxy_build_kernel<<<grid, 256, 0, s>>>(w.codes, w.scales, static_cast<std::int32_t>(n),
                                           base, base + codes,
                                           const_cast<float*>(out->gs));
    CUDA_CHECK(cudaGetLastError());
}

void lm_head_screen(const LmHeadProxy& p, const model::Fp8Weight& full, const __nv_bfloat16* mix,
                    std::int32_t rows, float* logits, LmScreenWs* ws, float delta,
                    std::int32_t cap, cudaStream_t s) {
    if (rows <= 0) return;
    const std::int32_t live = rows < kRows ? rows : kRows;
    const std::int32_t keep = cap < 1 ? 1 : (cap > kMaxCap ? kMaxCap : cap);

    // (1) activation rows -> NVFP4 plane (2 CTAs x 8 warps = the 16 padded rows).
    CUDA_CHECK(pdl_launch(screen_quantize_kernel, dim3(kRows / 8), dim3(256), 0, s, mix, live,
                          static_cast<std::uint8_t*>(ws->act_codes.p),
                          static_cast<std::uint8_t*>(ws->act_scales.p),
                          static_cast<float*>(ws->act_gs.p)));

    // (2) proxy GEMM: every vocabulary row, the quantized activation plane as A, every live token
    //     row written to `logits` (non-candidate columns keep the proxy value).
    static const cudaError_t attr = cudaFuncSetAttribute(
        screen_proxy_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (attr != cudaSuccess) throw std::runtime_error("lm_head_screen: shared memory attribute failed");
    CUDA_CHECK(pdl_launch(screen_proxy_gemm_kernel, dim3(kVocab / kTn), dim3(256), kSmem, s,
                          static_cast<const std::uint8_t*>(ws->act_codes.p),
                          static_cast<const std::uint8_t*>(ws->act_scales.p),
                          static_cast<const float*>(ws->act_gs.p),
                          p.codes, p.scales, p.gs, rows, logits));

    // (3) candidates per token: {v : proxy[t][v] >= max - delta}, at most `keep` of them.
    CUDA_CHECK(pdl_launch(screen_topk_kernel, dim3(rows), dim3(kScreenThreads), 0, s,
                          logits, rows, keep, delta,
                          static_cast<std::int32_t*>(ws->cand.p)));

    // (4) exact FP8 rescore of the candidate rows.
    const std::int32_t rescore_grid = (rows * kMaxCap + kRescoreWarps - 1) / kRescoreWarps;
    CUDA_CHECK(pdl_launch(screen_rescore_kernel, dim3(rescore_grid), dim3(kRescoreThreads), 0, s,
                          mix, full.codes, full.scales, rows, keep,
                          static_cast<const std::int32_t*>(ws->cand.p), logits));

    // (5) clamp the non-candidate columns below the candidate set (top-k consumers then see only
    //     exact candidate values unless the window misses the true top-k).
    CUDA_CHECK(pdl_launch(screen_clamp_kernel, dim3(rows), dim3(kClampThreads), 0, s,
                          static_cast<const std::int32_t*>(ws->cand.p), rows, logits));
}
}  // namespace qwengine::kernels
