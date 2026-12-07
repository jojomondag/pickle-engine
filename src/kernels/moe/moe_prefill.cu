// Prefill grouped NVFP4 MoE kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/prefill/{moe,wgemm}.cu (Apache-2.0):
//   H = 2048, I = 512, E = 256, TOPK = 8.
//   Softmax-renormalized top-8 routing, separate gate/up scale_2 per expert, standard SwiGLU,
//   fused shared-expert + 4-stream GR write. Two GEMM paths, chosen at workspace creation:
//   FP4 (default): activations quantized to NVFP4, native m16n8k64 E2M1 x E2M1 MMAs
//     (layout after basalt src/prefill/moe_fp4.cu, verified by test/fp4_layout_test.cu);
//   BF16 (PICKLE_MOE_BF16=1): on-the-fly NVFP4 weight decoding into BF16 MMA tiles.

#include "kernels/fast_prefill.h"
#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <vector>

// Activation terms of the FP4 path: 1 = single-pass A4 (default), 2 = Basalt's two-pass
// residual mode (a second E2M1 plane of the quantization residual; twice the MMAs).
#ifndef PICKLE_MOE_FP4_TERMS
#define PICKLE_MOE_FP4_TERMS 1
#endif

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;       // 2048
constexpr int kInter   = dims::kExpertInter;  // 512
constexpr int kExperts = dims::kExperts;      // 256
constexpr int kTopK    = dims::kTopK;         // 8

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u), __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

int moe_tile_rows(int T) { return T <= 512 ? 32 : 128; }

int moe_max_tiles_for(int T, int tr) { return kExperts + (T * kTopK) / tr; }

int moe_tiles_capacity(int max_T) {
    return std::max(moe_max_tiles_for(std::min(max_T, 512), 32), moe_max_tiles_for(max_T, 128));
}

// ------------------------------------------------------------------------------------- router

__global__ void prefill_topk_kernel(const float* __restrict__ logits, int ld, int T,
                                    int* __restrict__ idx, float* __restrict__ wts,
                                    int* __restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_sum;

    int sel_e[kTopK];
    float sel_w[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int be = kExperts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + i * 32;
            if (p[i] > best || (p[i] == best && id < be)) {
                best = p[i];
                be = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        sel_e[k] = be;
        sel_w[k] = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + i * 32 == be) p[i] = -INFINITY;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            idx[static_cast<std::size_t>(t) * kTopK + k] = sel_e[k];
            wts[static_cast<std::size_t>(t) * kTopK + k] = sel_w[k] * inv_w;
            atomicAdd(counts + sel_e[k], 1);
        }
    }
}

__global__ void __launch_bounds__(1024)
prefill_route_kernel(const int* __restrict__ idx, int T, int TR, MoePrefillWorkspace w, int dbg) {
    __shared__ int offs[kExperts], tile0[kExperts + 1], cursor[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int o = 0, tl = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int c = w.counts[e];
            offs[e] = o;
            tile0[e] = tl;
            o += c;
            tl += (c + TR - 1) / TR;
        }
        tile0[kExperts] = tl;
        *w.tiles_n = tl;
    }
    if (tid < kExperts) cursor[tid] = 0;
    __syncthreads();
    if (tid < kExperts) {
        const int c = w.counts[tid];
        for (int i = 0; i * TR < c; ++i) {
            w.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * TR, min(TR, c - i * TR), 0);
        }
    }
    for (int p = tid; p < T * kTopK; p += static_cast<int>(blockDim.x)) {
        const int e = idx[p];
        const int pos = offs[e] + atomicAdd(&cursor[e], 1);
        if (dbg && pos < 0) {
            printf("route dbg: p=%d e=%d offs[e]=%d counts[e]=%d pos=%d pair_token=%p\n", p, e,
                   offs[e], w.counts[e], pos, (const void*)w.pair_token);
        }
        const int pos_c = dbg ? std::max(0, std::min(pos, T * kTopK - 1)) : pos;
        w.pair_token[pos_c] = p / kTopK;
        w.pair_dst[pos_c] = p;
    }
}

// ------------------------------------------------------------------------------------- grouped GEMM

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64, AS = 3, NT = 256, KCH = BK / 8;

__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2(std::uint32_t byte_val) {
    std::uint32_t r;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.u8.u32 b0, %1;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(r)
        : "r"(byte_val));
    return r;
}

template <int K, int TM>
struct Cfg {
    static constexpr int CODE_ROW = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK = 128;
    static constexpr int R = WK / BK;   // 2
    static constexpr int KC = K / WK;   // 16 (Up) or 4 (Down)
    static constexpr int WS = TM <= 32 ? 6 : 3;
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE = WK / 2;       // 64
    static constexpr int WSTRIDE = WCODE + 16; // 80
    static constexpr int W_BYTES = TN * WSTRIDE;
    static constexpr int A_BYTES = TM * BK * 2;
    static constexpr int SC_BYTES = TN * SCALE_ROW;
    static constexpr int OFF_W = AS * A_BYTES;
    static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
    static constexpr int SMEM = (OFF_SC + SC_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct GemmArgs {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0 = nullptr;  // gate_factor (Up) or w2_factor (Down)
    const float* factors1 = nullptr;  // up_factor (Up) or w2_factor (Down)
    const std::uint16_t* a = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, 1) wgemm_kernel(const GemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    using C = Cfg<K, TM>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    const std::uint16_t* arow[TM / 32];
#pragma unroll
    for (int i = 0; i < TM / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < TM / 32; ++i) {
            const int r = (tid >> 3) + 32 * i, c = tid & 7;
            cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            cp_async16(ws + row * C::WSTRIDE + ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    for (int id = tid; id < C::SC_BYTES / 4; id += NT) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::SCALE_ROW) * static_cast<std::int64_t>(C::SCALE_ROW) +
                      (id * 4) % C::SCALE_ROW);
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c = lane & 3;
    const float f0 = __ldg(g.factors0 + e);
    const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto scales_of = [&](int ks, __nv_bfloat162 (&sc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(sc_smem + row * C::SCALE_ROW + ks * 4);
            const float2 lo = e4m3x2_to_float2(std::uint16_t(s4 & 0xffff));
            const float2 hi = e4m3x2_to_float2(std::uint16_t(s4 >> 16));
            sc[nt][0] = __float2bfloat162_rn(lo.x);
            sc[nt][1] = __float2bfloat162_rn(lo.y);
            sc[nt][2] = __float2bfloat162_rn(hi.x);
            sc[nt][3] = __float2bfloat162_rn(hi.y);
        }
    };
    // Native Blackwell NVFP4 -> BF16x2 decode without global factor (hoisted to FP32 epilogue):
    // E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, 100% exact in BF16 (8 sig bits).
    auto decode = [&](int ks, int kk, const __nv_bfloat162 (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const __nv_bfloat162 s = sc[nt][kk];
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + kc / 2);
            const std::uint32_t h0 = bf16x2_from_e2m1x2((wd.x >> (8 * c)) & 0xffu);
            const std::uint32_t h1 = bf16x2_from_e2m1x2((wd.y >> (8 * c)) & 0xffu);
            const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), s);
            const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), s);
            b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&p1);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };

    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
            __nv_bfloat162 sc0[2][4];
            scales_of(0, sc0);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, sc0, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        __nv_bfloat162 scn[2][4];
        if (more) scales_of(ks + 1, scn);
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, scn, bnext);
        };
        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(acc, A, bcur, lane, after); break;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * f0;
                const float c1 = acc[mt][nt][2 * half + 1] * f1;
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + row) * kInter + (n0 + cl) / 2] =
                        f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM>
void launch_wgemm(const GemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Cfg<K, TM>::SMEM;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_kernel<MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    wgemm_kernel<MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// Combine: sum_{k=0..7} wts[t,k] * down[t,k] + y_shared[t] -> 4-stream GR write into X.
__global__ void __launch_bounds__(kHidden / 4)
prefill_combine_gr_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                          const float* __restrict__ y_shared, const float* __restrict__ inj,
                          float* __restrict__ X) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);  // 0..511, owns channels 4c..4c+3
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const uint2 d = down[(static_cast<std::size_t>(t) * kTopK + k) * (kHidden / 4) + c];
        const float wk = wts[static_cast<std::size_t>(t) * kTopK + k];
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
    }
    if (y_shared != nullptr) {
        const float4 ys =
            *reinterpret_cast<const float4*>(y_shared + static_cast<std::size_t>(t) * kHidden + 4 * c);
        acc[0] += ys.x;
        acc[1] += ys.y;
        acc[2] += ys.z;
        acc[3] += ys.w;
    }
    const float4 g = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        float4* dst = reinterpret_cast<float4*>(
            X + (static_cast<std::size_t>(t) * dims::kStreams + s) * kHidden + 4 * c);
        float4 xv = *dst;
        xv.x = fmaf(gs[s], acc[0], xv.x);
        xv.y = fmaf(gs[s], acc[1], xv.y);
        xv.z = fmaf(gs[s], acc[2], xv.z);
        xv.w = fmaf(gs[s], acc[3], xv.w);
        *dst = xv;
    }
}


// ------------------------------------------------------------------------------------- FP4 path
//
// Native NVFP4 x NVFP4 tensor-core GEMM (m16n8k64, E2M1 codes with a UE4M3 scale per 16 values on
// both operands). The weights are used as stored (no repack, the decode kernels keep sharing the
// arrays); the activations are quantized on the fly into an "A4 plane":
//   codes  [pos][TERMS * K / 2]   sequential nibbles, byte j = (val[2j+1] << 4) | val[2j]
//   scales [pos][TERMS * K / 16]  one UE4M3 per 16 values
//   gs     [pos]                  FP32 row scale, multiplied back in the epilogue
// `pos` is the expert-sorted pair position, so the rows of a tile {e, pb, n} are the contiguous
// slab pos = pb .. pb + n - 1. With TERMS == 2 the 128-value k-tiles alternate term 1 / term 2
// (the residual of term 1 at the same row scale).

constexpr int kFp4Terms = PICKLE_MOE_FP4_TERMS;
static_assert(kFp4Terms == 1 || kFp4Terms == 2);

constexpr int KT = 2 * BK;            // values per pipeline stage (two m16n8k64 steps)
constexpr int B_STRIDE = 80;          // smem bytes per weight row and stage
constexpr int B_STAGE = TN * B_STRIDE;

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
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

// A-plane swizzle inside a 64-byte smem row: the four 16-byte chunks rotate with rr >> 1.
__device__ __forceinline__ int swz4(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

__device__ __forceinline__ float e2m1_mag(unsigned c) {
    const unsigned m = c & 7u;
    if (m < 2u) return 0.5f * static_cast<float>(m);
    return ((m & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((m >> 1) - 1u));
}

// Two floats -> one byte of E2M1 codes (round to nearest even, saturating): lo in the low nibble.
__device__ __forceinline__ std::uint32_t e2m1x2_from_f32(float lo, float hi) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c)
        : "f"(lo), "f"(hi));
    return c & 0xffu;
}

// UE4M3 scale of a block whose largest magnitude is `m` (in units of the row scale g), and the
// reciprocal of the scale that was actually stored.
__device__ __forceinline__ std::uint8_t fp4_block_scale(float m, float g, float inv_g, float& inv) {
    const __nv_fp8_storage_t sb =
        __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g = sd * g;
    const float raw = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    inv = isfinite(raw) ? raw : 0.0f;
    return static_cast<std::uint8_t>(sb);
}

__device__ __forceinline__ void fp4_pack16(const float* x, float inv, std::uint32_t (&w)[2]) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j >> 2] |= e2m1x2_from_f32(x[2 * j] * inv, x[2 * j + 1] * inv) << (8 * (j & 3));
    }
}

// Activation quantizer, one warp per row. GATHER: row `pos` is token pair_token[pos] of x
// (the Up input); otherwise row `pos` of src (the SwiGLU output h, already in pair order).
template <int K, bool GATHER, int TERMS>
__global__ void __launch_bounds__(256)
fp4_quantize_kernel(const __nv_bfloat16* __restrict__ src, const std::int32_t* __restrict__ pair_token,
                    int rows, std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                    float* __restrict__ gs) {
    constexpr int NB = K / 16, NBL = NB / 32;
    static_assert(NB % 32 == 0 && K % KT == 0);
    const int pos = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (pos >= rows) return;
    const std::size_t srow = GATHER ? static_cast<std::size_t>(pair_token[pos]) : pos;
    const uint4* in = reinterpret_cast<const uint4*>(src + srow * K);

    float xv[NBL][16], bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        const uint4 q0 = in[2 * b], q1 = in[2 * b + 1];
        const std::uint32_t u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[i][2 * j] = bf_lo(u[j]);
            xv[i][2 * j + 1] = bf_hi(u[j]);
            m = fmaxf(m, fmaxf(fabsf(xv[i][2 * j]), fabsf(xv[i][2 * j + 1])));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    std::uint8_t* crow = codes + static_cast<std::size_t>(pos) * (TERMS * K / 2);
    std::uint8_t* srow_out = scales + static_cast<std::size_t>(pos) * (TERMS * K / 16);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        const int kt = b >> 3, sub = b & 7;  // 128-value k-tile, 16-value block inside it
        float inv;
        const std::uint8_t sb = fp4_block_scale(bm[i], g, inv_g, inv);
        std::uint32_t w[2];
        fp4_pack16(xv[i], inv, w);
        *reinterpret_cast<uint2*>(crow + (kt * TERMS) * (KT / 2) + 8 * sub) = make_uint2(w[0], w[1]);
        srow_out[(kt * TERMS) * (KT / 16) + sub] = sb;
        if constexpr (TERMS == 2) {
            // Residual of term 1 at the same row scale, with its own block scale.
            const float sd_g = inv > 0.0f ? 1.0f / inv : 0.0f;
            float m2 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned c = (w[j >> 3] >> (4 * (j & 7))) & 15u;
                const float d = e2m1_mag(c) * sd_g;
                xv[i][j] -= (c & 8u) ? -d : d;
                m2 = fmaxf(m2, fabsf(xv[i][j]));
            }
            float inv2;
            const std::uint8_t sb2 = fp4_block_scale(m2, g, inv_g, inv2);
            std::uint32_t w2[2];
            fp4_pack16(xv[i], inv2, w2);
            *reinterpret_cast<uint2*>(crow + (kt * TERMS + 1) * (KT / 2) + 8 * sub) =
                make_uint2(w2[0], w2[1]);
            srow_out[(kt * TERMS + 1) * (KT / 16) + sub] = sb2;
        }
    }
}

template <int TM, int TERMS>
struct Fp4Cfg {
    static constexpr int NS = (TM > 32 && TERMS > 1) ? 3 : 4;  // pipeline stages
    static constexpr int A_CODE = TM * (KT / 2);                // 64 code bytes per row
    static constexpr int A_STAGE = A_CODE + TM * (KT / 16);     // + 8 scale bytes per row
    static constexpr int STAGE = TERMS * A_STAGE + B_STAGE;
    static constexpr int OFF_B = NS * TERMS * A_STAGE;
    static constexpr int SMEM = NS * STAGE;
    static_assert(SMEM % 16 == 0 && SMEM <= 101376);
};

struct Fp4Args {
    const std::uint8_t* codes = nullptr;     // weights [E][NE][K / 2]
    const std::uint8_t* scales = nullptr;    // weights [E][NE][K / 16]
    const float* factors0 = nullptr;         // gate_factor (Up) or w2_factor (Down)
    const float* factors1 = nullptr;         // up_factor (Up) or w2_factor (Down)
    const std::uint8_t* a_codes = nullptr;   // A4 plane codes
    const std::uint8_t* a_scales = nullptr;  // A4 plane scales
    const float* a_gs = nullptr;             // A4 row scales
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

// Block = one tile of up to TM pairs of one expert x TN = 128 weight rows. 8 warps, each owning
// 16 weight rows (two n8 tiles) for all TM rows. Per stage (128 values of K) the smem holds
//   A: [TERMS][TM rows][64 B codes, 16-byte chunks swizzled] then [TM rows][8 B scales]
//   B: [128 rows][80 B] = 8 pad | 4 scales (k 0..63) | 4 scales (k 64..127) | 32 codes | 32 codes
// i.e. the verified 4-scale + 32-code group per 64 values, with the two groups' scale words kept
// adjacent so that both code runs are 16-byte aligned for cp.async (the weight arrays stay
// un-repacked in global memory).
template <Mode MODE, int K, int TM, int TERMS>
__global__ void __launch_bounds__(NT, 1) fp4_gemm_kernel(const Fp4Args g) {
    constexpr int NKT = K / KT;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    constexpr int CODE_ROW = K / 2, SCALE_ROW = K / 16;
    using C = Fp4Cfg<TM, TERMS>;
    static_assert(K % KT == 0 && TN * 2 == NT && TM * 4 <= 2 * NT);
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * SCALE_ROW;
    // For Mode::Up, a4x is quantized once per token [T] (8x less quantize work & L2-resident)
    // and gathered via pair_token[pb + r]; for Mode::Down, a4h is contiguous [pb + r].
    __shared__ int row_tok[TM];
    if constexpr (MODE == Mode::Up) {
        if (tid < n) row_tok[tid] = g.w.pair_token[pb + tid];
        __syncthreads();
    }
    const std::uint8_t* a_code_tile = g.a_codes + static_cast<std::size_t>(pb) * (TERMS * CODE_ROW);
    const std::uint8_t* a_scale_tile =
        g.a_scales + static_cast<std::size_t>(pb) * (TERMS * SCALE_ROW);

    auto load_stage = [&](int kt) {
        const int slot = kt % C::NS;
        unsigned char* bs = smem + C::OFF_B + slot * B_STAGE;
#pragma unroll
        for (int u = 0; u < TERMS; ++u) {
            unsigned char* as = smem + (slot * TERMS + u) * C::A_STAGE;
            const int ka = kt * TERMS + u;
#pragma unroll
            for (int i = 0; i < (TM * 4 + NT - 1) / NT; ++i) {
                const int id = tid + i * NT, r = id >> 2, q = id & 3;
                if (r < n) {  // n <= TM
                    const std::uint8_t* src_code =
                        (MODE == Mode::Up)
                            ? (g.a_codes + static_cast<std::size_t>(row_tok[r]) * (TERMS * CODE_ROW))
                            : (a_code_tile + static_cast<std::size_t>(r) * (TERMS * CODE_ROW));
                    cp_async16(as + r * 64 + ((q ^ ((r >> 1) & 3)) << 4),
                               src_code + ka * (KT / 2) + q * 16);
                }
            }
            if (tid < n) {
                const std::uint8_t* src_scale =
                    (MODE == Mode::Up)
                        ? (g.a_scales + static_cast<std::size_t>(row_tok[tid]) * (TERMS * SCALE_ROW))
                        : (a_scale_tile + static_cast<std::size_t>(tid) * (TERMS * SCALE_ROW));
                cp_async8(as + C::A_CODE + tid * 8, src_scale + ka * (KT / 16));
            }
        }
        // Weight rows: two threads per row, one 64-value group (4 scales + 32 codes) each.
        const int row = tid >> 1, part = tid & 1;
        const std::uint8_t* cs =
            code_tile + static_cast<std::int64_t>(row) * CODE_ROW + kt * (KT / 2) + part * 32;
        unsigned char* d = bs + row * B_STRIDE;
        cp_async16(d + 16 + 32 * part, cs);
        cp_async16(d + 32 + 32 * part, cs + 16);
        cp_async4(d + 8 + 4 * part,
                  scale_tile + static_cast<std::int64_t>(row) * SCALE_ROW + kt * (KT / 16) + part * 4);
    };

#pragma unroll
    for (int j = 0; j < C::NS - 1; ++j) {
        if (j < NKT) load_stage(j);
        cp_commit();
    }

    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const float f0 = __ldg(g.factors0 + e);
    const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

#pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
        cp_wait<C::NS - 2>();
        __syncthreads();
        if (kt + C::NS - 1 < NKT) load_stage(kt + C::NS - 1);
        cp_commit();
        const int slot = kt % C::NS;
        const unsigned char* bs = smem + C::OFF_B + slot * B_STAGE;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            std::uint32_t b0[2], b1[2], sb[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const unsigned char* p = bs + (warp * 16 + nt * 8 + group) * B_STRIDE;
                b0[nt] = *reinterpret_cast<const std::uint32_t*>(p + 16 + 32 * s + 4 * tig);
                b1[nt] = *reinterpret_cast<const std::uint32_t*>(p + 32 + 32 * s + 4 * tig);
                // Scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0.
                const std::uint32_t v =
                    *reinterpret_cast<const std::uint32_t*>(p + 8 + 4 * s) & 0x7f7f7f7fu;
                sb[nt] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
#pragma unroll
            for (int u = 0; u < TERMS; ++u) {  // the weight fragments serve both terms
                const unsigned char* as = smem + (slot * TERMS + u) * C::A_STAGE;
#pragma unroll
                for (int mt = 0; mt < TM / 16; ++mt) {
                    if (mt >= mact) continue;
                    const int row = mt * 16 + a_row;
                    std::uint32_t af[4];
                    ldmatrix_x4(af[0], af[1], af[2], af[3],
                                smem_addr(as + row * 64 + swz4(row, s * 32 + a_col)));
                    const std::uint32_t asc = *reinterpret_cast<const std::uint32_t*>(
                        as + C::A_CODE + (mt * 16 + sfa_row) * 8 + 4 * s);
                    mma_fp4(acc[mt][0], af, b0[0], b1[0], asc, sb[0]);
                    mma_fp4(acc[mt][1], af, b0[1], b1[1], asc, sb[1]);
                }
            }
        }
    }
    cp_wait<0>();

    // Epilogue: expert factor (gate and up kept separate) x activation row scale, in FP32.
#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (t >= n) continue;
            const float gr = g.a_gs[(MODE == Mode::Up) ? row_tok[t] : (pb + t)];
            const float fg0 = f0 * gr, fg1 = f1 * gr;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int cl = warp * 16 + 2 * tig + 8 * r;
                const float c0 = acc[mt][r][2 * h] * fg0;
                const float c1 = acc[mt][r][2 * h + 1] * fg1;
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + t) * kInter + (n0 + cl) / 2] = f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + t];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM>
void launch_fp4_gemm(const Fp4Args& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Fp4Cfg<TM, kFp4Terms>::SMEM;
    static const cudaError_t attr =
        cudaFuncSetAttribute(fp4_gemm_kernel<MODE, K, TM, kFp4Terms>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    fp4_gemm_kernel<MODE, K, TM, kFp4Terms><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <int K, bool GATHER>
void launch_fp4_quantize(const __nv_bfloat16* src, const std::int32_t* pair_token, int rows,
                         std::uint8_t* codes, std::uint8_t* scales, float* gs,
                         cudaStream_t stream) {
    fp4_quantize_kernel<K, GATHER, kFp4Terms><<<(rows + 7) / 8, 256, 0, stream>>>(
        src, pair_token, rows, codes, scales, gs);
    CUDA_CHECK(cudaGetLastError());
}

// Workspace walk shared by the size query and the carve. The FP4 planes come after the fields of
// the BF16 path, so the BF16 layout is a prefix of the FP4 one.
MoePrefillWorkspace moe_prefill_layout(std::uint8_t* p, std::int32_t max_tokens, bool fp4,
                                       std::size_t& bytes) {
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    auto take = [&](auto*& field, std::size_t n) {
        using T = std::remove_reference_t<decltype(*field)>;
        field = reinterpret_cast<T*>(p + off);
        off = align_up<256>(off + sizeof(T) * n);  // 256 | 16: every field is 16-byte aligned
    };
    take(ws.idx, pairs);
    take(ws.wts, pairs);
    take(ws.counts, kExperts);
    take(ws.tiles_n, 1);
    take(ws.tiles, tiles);
    take(ws.pair_token, pairs);
    take(ws.pair_dst, pairs);
    take(ws.act, pairs * kInter);
    take(ws.down, pairs * kHidden);
    if (fp4) {
        const std::size_t toks = static_cast<std::size_t>(max_tokens);
        take(ws.a4x_codes, toks * (kFp4Terms * kHidden / 2));
        take(ws.a4x_scales, toks * (kFp4Terms * kHidden / 16));
        take(ws.a4x_gs, toks);
        take(ws.a4h_codes, pairs * (kFp4Terms * kInter / 2));
        take(ws.a4h_scales, pairs * (kFp4Terms * kInter / 16));
        take(ws.a4h_gs, pairs);
    }
    bytes = off;
    return ws;
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    // One allocation that fits either path (the switch is read at workspace creation).
    std::size_t fp4 = 0, bf16 = 0;
    moe_prefill_layout(nullptr, max_tokens, true, fp4);
    moe_prefill_layout(nullptr, max_tokens, false, bf16);
    return std::max(fp4, bf16);
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    // PICKLE_MOE_BF16=1 keeps the BF16 tensor-core path (A/B parity, rollback); default FP4.
    static const bool bf16 = [] {
        const char* e = std::getenv("PICKLE_MOE_BF16");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    std::size_t bytes = 0;
    MoePrefillWorkspace ws =
        moe_prefill_layout(static_cast<std::uint8_t*>(base), max_tokens, true, bytes);
    ws.fp4 = !bf16;
    return ws;
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
    prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                         ws.wts, ws.counts);
    CUDA_CHECK(cudaGetLastError());
    static const bool dbg = std::getenv("PICKLE_MOE_DEBUG") != nullptr;
    if (dbg) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::int32_t> c(kExperts);
        CUDA_CHECK(cudaMemcpy(c.data(), ws.counts, kExperts * 4, cudaMemcpyDeviceToHost));
        std::int32_t sum = 0, neg = 0;
        for (const std::int32_t v : c) {
            sum += v;
            neg += (v < 0);
        }
        // Router logits of token 53 (the p=424.. row that produced e=256): NaN check.
        std::vector<float> row(8);
        CUDA_CHECK(cudaMemcpy(row.data(), router_logits + std::size_t(53) * router_ld, 8 * 4,
                              cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "moe_prefill dbg: T=%d counts_sum=%d neg=%d row53=%g,%g,%g,%g,%g,%g,%g,%g "
                    "pair_token=%p\n",
                    T, sum, neg, row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
                    (const void*)ws.pair_token);
    }
    const int tm = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    prefill_route_kernel<<<1, 1024, 0, stream>>>(ws.idx, T, tm, ws, dbg ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());

    const int pairs = T * kTopK;
    if (ws.fp4 && fast_prefill(T)) {
        // quantize x -> up (+SwiGLU) -> quantize h -> down, all on NVFP4 x NVFP4 MMAs.
        launch_fp4_quantize<kHidden, false>(x, nullptr, T, ws.a4x_codes, ws.a4x_scales,
                                            ws.a4x_gs, stream);
        Fp4Args up_args;
        up_args.codes = experts.w13;
        up_args.scales = experts.w13_scale;
        up_args.factors0 = experts.w13_gate_factor;
        up_args.factors1 = experts.w13_up_factor;
        up_args.a_codes = ws.a4x_codes;
        up_args.a_scales = ws.a4x_scales;
        up_args.a_gs = ws.a4x_gs;
        up_args.w = ws;
        up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
        if (tm == 32) {
            launch_fp4_gemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
        } else {
            launch_fp4_gemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
        }

        launch_fp4_quantize<kInter, false>(ws.act, nullptr, pairs, ws.a4h_codes, ws.a4h_scales,
                                           ws.a4h_gs, stream);
        Fp4Args dn_args;
        dn_args.codes = experts.w2;
        dn_args.scales = experts.w2_scale;
        dn_args.factors0 = experts.w2_factor;
        dn_args.factors1 = experts.w2_factor;
        dn_args.a_codes = ws.a4h_codes;
        dn_args.a_scales = ws.a4h_scales;
        dn_args.a_gs = ws.a4h_gs;
        dn_args.w = ws;
        dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
        if (tm == 32) {
            launch_fp4_gemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
        } else {
            launch_fp4_gemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
        }
    } else {
        GemmArgs up_args;
        up_args.codes = experts.w13;
        up_args.scales = experts.w13_scale;
        up_args.factors0 = experts.w13_gate_factor;
        up_args.factors1 = experts.w13_up_factor;
        up_args.a = reinterpret_cast<const std::uint16_t*>(x);
        up_args.w = ws;
        up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
        if (tm == 32) {
            launch_wgemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
        } else {
            launch_wgemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
        }

        GemmArgs dn_args;
        dn_args.codes = experts.w2;
        dn_args.scales = experts.w2_scale;
        dn_args.factors0 = experts.w2_factor;
        dn_args.factors1 = experts.w2_factor;
        dn_args.a = reinterpret_cast<const std::uint16_t*>(ws.act);
        dn_args.w = ws;
        dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
        if (tm == 32) {
            launch_wgemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
        } else {
            launch_wgemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
        }
    }

    prefill_combine_gr_kernel<<<T, kHidden / 4, 0, stream>>>(
        reinterpret_cast<const uint2*>(ws.down), ws.wts, y_shared, inj, X);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
