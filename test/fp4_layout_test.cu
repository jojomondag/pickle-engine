// Standalone verification of the NVFP4 plane layout for PickleEngine's MoE FP4 rewrite.
//
// Test 1 (prefill): replicate Basalt's batch_gemm_kernel inner loop for ONE warp
//   (warp_m=0, warp_n=0 => 64 tokens x 32 rows, one 128-value k-tile), using the
//   plane weight layout + ldmatrix activation loader + mma_fp4 (m16n8k64 e2m1).
//   Compare the accumulated D (x token scale) against a scalar reference GEMM.
//
// Test 2 (decode): shuffle a 64-value group's plane code bytes back to sequential order
//   and check decode_nvfp4 gives bit-identical bf16x2 words as decoding the sequential
//   layout directly. (The mma_frag itself is unchanged pickle code.)
//
// Build: /opt/cuda/bin/nvcc -arch=sm_120a -O2 fp4_layout_test.cu -o fp4_layout_test

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x)                                                              \
    do {                                                                   \
        cudaError_t e_ = (x);                                              \
        if (e_ != cudaSuccess) {                                           \
            printf("CUDA error %s at line %d\n", cudaGetErrorString(e_),   \
                   __LINE__);                                              \
            return 1;                                                      \
        }                                                                  \
    } while (0)

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                            uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma_fp4(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                        uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId),
          "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}
__device__ __forceinline__ int swz(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

__host__ __device__ inline float e2m1_mag(uint32_t c) {
    c &= 7u;
    if (c < 2u) return 0.5f * static_cast<float>(c);
    return ((c & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((c >> 1) - 1u));
}
__host__ __device__ inline float e2m1_val(uint32_t c) {
    return (c & 8u) ? -e2m1_mag(c) : e2m1_mag(c);
}
__host__ __device__ inline float e4m3_val(uint32_t v) {
    const uint32_t s = v >> 7, m = v & 7u, e = (v >> 3) & 0xfu;
    if (e == 0) return static_cast<float>(m) * 0.001953125f;  // subnormal: m * 2^-9
    if (e == 0xf && m == 7) return 448.0f;
    // e4m3 exponent bias 7 -> f32 bias 127: add 120 to the exponent field.
    uint32_t bits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// ---------------------------------------------------------------- plane repack
// ACTIVATION plane (e2m1_block layout): one 64-value group -> 36 plane bytes.
//   plane[0..3]   = scale bytes
//   plane[4+8s+j] = (val[16s+j+8] << 4) | val[16s+j],  s=0..3, j=0..7
//   where val[v] = og[v/2] nibble v%2.  (ldmatrix A-loader reads this.)
__host__ __device__ inline void repack_group_act(const uint8_t* og, const uint8_t* os,
                                                 uint8_t* plane) {
    for (int s = 0; s < 4; ++s) plane[s] = os[s];
    // SEQUENTIAL: plane code byte (8s+j) = (val[16s+2j+1] << 4) | val[16s+2j],
    // val[v] = og[v/2] nibble v%2.  The ldmatrix loads plane byte m into af[0]'s
    // byte m, whose low nibble is a_{2m} (col 2m) and high nibble a_{2m+1} (col 2m+1),
    // so the codes must be sequential, not the e2m1_block (j, j+8) shuffle.
    for (int s = 0; s < 4; ++s)
        for (int j = 0; j < 8; ++j) {
            const int v0 = 16 * s + 2 * j;
            const uint8_t a = og[v0 / 2];
            const uint8_t an = (v0 & 1) ? (a >> 4) : (a & 0xfu);
            const uint8_t b = og[(v0 + 1) / 2];
            const uint8_t bn = ((v0 + 1) & 1) ? (b >> 4) : (b & 0xfu);
            plane[4 + 8 * s + j] = static_cast<uint8_t>((bn << 4) | an);
        }
}
// WEIGHT plane (ggml NVFP4 blob layout): codes stay sequential.
//   plane[0..3]  = scale bytes;  plane[4..35] = the 32 sequential code bytes verbatim.
// The B-loader (b0 = p+4+4*tig, b1 = p+20+4*tig) reads this because code byte (4*tig+m)
// holds k = 8*tig+2m (low nibble) and 8*tig+2m+1 (high nibble) = the m16n8k64 B order.
__host__ __device__ inline void repack_group_wt(const uint8_t* og, const uint8_t* os,
                                                uint8_t* plane) {
    for (int s = 0; s < 4; ++s) plane[s] = os[s];
    for (int j = 0; j < 32; ++j) plane[4 + j] = og[j];
}

// ---------------------------------------------------------------- decode chunk (host+device)
struct ChunkNvfp4 {
    uint4 q;
    uint16_t s;
};
__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(uint16_t v) {
#ifdef __CUDA_ARCH__
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
#else
    // host: decode two e4m3 -> two f16, pack low=elem0, high=elem1
    auto dec = [](uint8_t b) -> uint16_t {
        const uint32_t s = b >> 7, m = b & 7u, e = (b >> 3) & 0xfu;
        uint32_t bits;
        if (e == 0) bits = (s << 15) | (static_cast<uint32_t>(m) << 10);  // subnormal f16
        else if (e == 0xf && m == 7) bits = (s << 15) | (0x1fu << 10) | (7u << 7);
        else bits = (s << 15) | (e << 10) | (m << 7);
        return static_cast<uint16_t>(bits);
    };
    return static_cast<uint32_t>(dec(v & 0xff)) | (static_cast<uint32_t>(dec(v >> 8)) << 16);
#endif
}
__device__ __forceinline__ void bf16x2_from_e2m1x4(uint32_t w, uint32_t (&b)[4]) {
#ifdef __CUDA_ARCH__
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
#else
    // host: 8 e2m1 (2 per byte) -> 8 bf16 -> 4 bf16x2
    auto e2m1_bf16 = [](uint8_t c) -> uint16_t {
        const uint32_t s = c >> 3, m = c & 7u;
        uint32_t bits;
        float f = e2m1_mag(m);
        if (s) f = -f;
        memcpy(&bits, &f, 4);
        return static_cast<uint16_t>(bits >> 16);  // bf16 = top 16 bits of f32
    };
    for (int i = 0; i < 4; ++i) {
        const uint8_t byte = (w >> (8 * i)) & 0xffu;
        const uint16_t lo = e2m1_bf16(byte & 0xfu);
        const uint16_t hi = e2m1_bf16(byte >> 4);
        b[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
#endif
}
__device__ __forceinline__ void decode_nvfp4(const ChunkNvfp4& ch, uint32_t (&o)[16]) {
    const uint32_t s2 = f16x2_from_e4m3x2(ch.s);
    const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&s2));
    const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x);
    const __nv_bfloat162 shi = __float2bfloat162_rn(sf.y);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        bf16x2_from_e2m1x4(words[w], h);
        const __nv_bfloat162 sc = w < 2 ? slo : shi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __nv_bfloat162 cs = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h[b]), sc);
            o[4 * w + b] = *reinterpret_cast<const uint32_t*>(&cs);
        }
    }
}

// Plane-aware load_chunk: 32-value chunk c from the plane layout.
//   group g = c/2 (36 bytes: 4 scale + 32 sequential code); half h = c%2.
//   h=0 -> values 0..31  = plane code bytes pg[0..15]  + scale bytes 0,1
//   h=1 -> values 32..63 = plane code bytes pg[16..31] + scale bytes 2,3
// The codes are already sequential, so no shuffle -- just copy the right 16 bytes.
__device__ __forceinline__ ChunkNvfp4 load_chunk_plane(const uint8_t* plane, int c) {
    const uint8_t* grp = plane + (c >> 1) * 36;
    const int half = c & 1;
    ChunkNvfp4 ch;
    ch.q.x = *(const uint32_t*)(grp + 4 + half * 16);
    ch.q.y = *(const uint32_t*)(grp + 8 + half * 16);
    ch.q.z = *(const uint32_t*)(grp + 12 + half * 16);
    ch.q.w = *(const uint32_t*)(grp + 16 + half * 16);
    ch.s = static_cast<uint16_t>(grp[half * 2] | (grp[half * 2 + 1] << 8));
    return ch;
}

// ---------------------------------------------------------------- Test 1: prefill
constexpr int kTileTokens = 64;
constexpr int kKTile = 128;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAStage = kACodeBytes + kTileTokens * kKTile / 16; // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;

// Fills smem with the activation plane (swizzled) and the weight plane (odd-shifted),
// then runs one warp's mma_fp4 over a 64-token x 32-row x 128-value block.
__global__ void test1_kernel(const uint8_t* a_codes,  // [64][64] sequential codes
                             const uint8_t* a_scales, // [64][8]
                             const float* g,          // [64]
                             const uint8_t* w_plane,  // [32][72] plane rows
                             float* out) {            // [64][32]
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* as = smem;
    uint8_t* bs = smem + kAStage;

    // --- activation plane, like Basalt's SMEM after the cp_async load: the quantize
    // writes a4 swizzled, but the cp_async (a_dst = (q ^ ((rr>>1)&3))<<4) re-swizzles it
    // back to NATURAL order, so sub-block b lands at byte offset 8*b. The ldmatrix then
    // reads it with swz(row, s*32+a_col).
    for (int rr = threadIdx.x; rr < kTileTokens; rr += blockDim.x) {
        for (int grp = 0; grp < 2; ++grp) {
            uint8_t pg[36];
            repack_group_act(a_codes + rr * 64 + grp * 32, a_scales + rr * 8 + grp * 4, pg);
            for (int s = 0; s < 4; ++s) {
                const int b = grp * 4 + s;  // sub-block index 0..7
                *(uint2*)(as + rr * 64 + swz(rr, 8 * b)) = *(uint2*)(pg + 4 + 8 * s);
                as[kACodeBytes + rr * 8 + b] = pg[s];
            }
        }
    }
    // --- weight plane (odd-shifted), like Basalt load_stage ---
    for (int row = threadIdx.x; row < 32; row += blockDim.x) {
        const int odd = static_cast<int>((reinterpret_cast<uintptr_t>(w_plane + row * 72) >> 3) & 1u);
        memcpy(bs + row * kBRowStride + (odd << 3), w_plane + row * 72, 72);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        uint32_t b0[4], b1[4], sb[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int sr = r * 8 + group;  // b_tile_row<false>(0,r) + group
            const int odd =
                static_cast<int>((reinterpret_cast<uintptr_t>(w_plane + sr * 72) >> 3) & 1u);
            const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
            b0[r] = *(const uint32_t*)(p + 4 + 4 * tig);
            b1[r] = *(const uint32_t*)(p + 20 + 4 * tig);
            uint32_t v = *(const uint32_t*)p & 0x7f7f7f7fu;
            sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
        }
        uint32_t af[4][4], asc[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int row = mt * 16 + a_row;
            ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                        smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
            asc[mt] = *(const uint32_t*)(as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
    }

    // epilogue (non-SWIGLU, non-FLAT): out[t][col] = acc * g[t]
    for (int mt = 0; mt < 4; ++mt)
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            const float gg = g[t];
            for (int r = 0; r < 4; ++r) {
                const int col = 2 * tig + 8 * r;  // warp_n=0, rb=0
                out[t * 32 + col] = acc[mt][r][2 * h] * gg;
                out[t * 32 + col + 1] = acc[mt][r][2 * h + 1] * gg;
            }
        }
}

// ---------------------------------------------------------------- Test 2 kernel
// For each 32-value chunk c: decode the sequential layout and the plane layout,
// compare the 16 bf16x2 words. One thread per chunk.
__global__ void test2_kernel(const uint8_t* w_seq,   // [K2/2] sequential codes
                             const uint8_t* w_sc,    // [K2/16] sequential scales
                             const uint8_t* w_plane, // [(K2/64)*36] plane
                             int nchunk, int* bad) {
    const int c = threadIdx.x;
    if (c >= nchunk) return;
    ChunkNvfp4 seq, pl;
    seq.q = *reinterpret_cast<const uint4*>(w_seq + 16 * c);
    seq.s = static_cast<uint16_t>(w_sc[2 * c] | (w_sc[2 * c + 1] << 8));
    pl = load_chunk_plane(w_plane, c);
    uint32_t o_seq[16], o_pl[16];
    decode_nvfp4(seq, o_seq);
    decode_nvfp4(pl, o_pl);
    for (int i = 0; i < 16; ++i)
        if (o_seq[i] != o_pl[i]) atomicOr(bad, 1);
}

// ---------------------------------------------------------------- host main
int main() {
    // ---- Test 1 ----
    const int NT = 64, NW = 32, KV = 128;
    uint8_t* a_codes = new uint8_t[NT * 64];
    uint8_t* a_scales = new uint8_t[NT * 8];
    float* g = new float[NT];
    uint8_t* w_seq = new uint8_t[NW * 64];
    uint8_t* w_sc = new uint8_t[NW * 8];
    uint8_t* w_plane = new uint8_t[NW * 72];
    srand(1234);
    for (int r = 0; r < NT; ++r) {
        for (int k = 0; k < 64; ++k) a_codes[r * 64 + k] = rand() & 0xff;
        for (int b = 0; b < 8; ++b) a_scales[r * 8 + b] = 0x38;  // e4m3 1.0
        g[r] = 1.0f + 0.001f * r;
    }
    for (int r = 0; r < NW; ++r) {
        for (int k = 0; k < 64; ++k) w_seq[r * 64 + k] = rand() & 0xff;
        for (int b = 0; b < 8; ++b) w_sc[r * 8 + b] = 0x38;
    }
    for (int r = 0; r < NW; ++r)
        for (int grp = 0; grp < 2; ++grp)
            repack_group_wt(w_seq + r * 64 + grp * 32, w_sc + r * 8 + grp * 4,
                            w_plane + r * 72 + grp * 36);

    float* out = new float[NT * NW];
    uint8_t *d_acodes, *d_ascales, *d_wplane, *d_smem;
    float *d_g, *d_out;
    const int smem1 = kAStage + NW * kBRowStride;
    CK(cudaMalloc(&d_acodes, NT * 64));
    CK(cudaMalloc(&d_ascales, NT * 8));
    CK(cudaMalloc(&d_g, NT * sizeof(float)));
    CK(cudaMalloc(&d_wplane, NW * 72));
    CK(cudaMalloc(&d_smem, smem1));
    CK(cudaMalloc(&d_out, NT * NW * sizeof(float)));
    CK(cudaMemcpy(d_acodes, a_codes, NT * 64, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ascales, a_scales, NT * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g, g, NT * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wplane, w_plane, NW * 72, cudaMemcpyHostToDevice));

    CK(cudaFuncSetAttribute(test1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1));
    test1_kernel<<<1, 256, smem1>>>(d_acodes, d_ascales, d_g, d_wplane, d_out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out, d_out, NT * NW * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0;
    int worst_t = -1, worst_col = -1;
    for (int t = 0; t < NT; ++t)
        for (int col = 0; col < NW; ++col) {
            double ref = 0;
            for (int k = 0; k < KV; ++k) {
                const int b = k / 16;
                const float av = e2m1_val(a_codes[t * 64 + k / 2] >> (4 * (k & 1))) *
                                 e4m3_val(a_scales[t * 8 + b]);
                const float bv = e2m1_val(w_seq[col * 64 + k / 2] >> (4 * (k & 1))) *
                                 e4m3_val(w_sc[col * 8 + b]);
                ref += (double)av * bv;
            }
            ref *= g[t];
            const double err = fabs(ref - out[t * NW + col]);
            if (err > max_err) { max_err = err; worst_t = t; worst_col = col; }
        }
    printf("Test1 (prefill mma_fp4 plane): max_err = %.6g  %s\n", max_err,
           max_err < 1e-2 ? "PASS" : "FAIL");
    if (worst_t >= 0) {
        double ref = 0;
        for (int k = 0; k < KV; ++k) {
            const int b = k / 16;
            const float av = e2m1_val(a_codes[worst_t * 64 + k / 2] >> (4 * (k & 1))) *
                             e4m3_val(a_scales[worst_t * 8 + b]);
            const float bv = e2m1_val(w_seq[worst_col * 64 + k / 2] >> (4 * (k & 1))) *
                             e4m3_val(w_sc[worst_col * 8 + b]);
            ref += (double)av * bv;
        }
        ref *= g[worst_t];
        printf("  worst t=%d col=%d ref %.6f got %.6f\n", worst_t, worst_col, ref,
               out[worst_t * NW + worst_col]);
    }

    // ---- Test 1b: isolate the B-side. A = all e2m1 code 2 (value 1.0), scales 1.0, g = 1.0.
    // Then D[i][j] = sum_k B_val[k][j].
    {
        uint8_t* ac1 = new uint8_t[NT * 64];
        uint8_t* as1 = new uint8_t[NT * 8];
        float* g1 = new float[NT];
        for (int i = 0; i < NT * 64; ++i) ac1[i] = 0x22;  // code 2 = e2m1 value 1.0
        for (int i = 0; i < NT * 8; ++i) as1[i] = 0x38;   // e4m3 1.0
        for (int i = 0; i < NT; ++i) g1[i] = 1.0f;
        uint8_t *d_ac1, *d_as1;
        float *d_g1;
        CK(cudaMalloc(&d_ac1, NT * 64));
        CK(cudaMalloc(&d_as1, NT * 8));
        CK(cudaMalloc(&d_g1, NT * sizeof(float)));
        CK(cudaMemcpy(d_ac1, ac1, NT * 64, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_as1, as1, NT * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_g1, g1, NT * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0, NT * NW * sizeof(float)));
        test1_kernel<<<1, 256, smem1>>>(d_ac1, d_as1, d_g1, d_wplane, d_out);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out, d_out, NT * NW * sizeof(float), cudaMemcpyDeviceToHost));
        double berr = 0;
        for (int col = 0; col < NW; ++col) {
            double ref = 0;
            for (int k = 0; k < KV; ++k)
                ref += (double)e2m1_val(w_seq[col * 64 + k / 2] >> (4 * (k & 1))) *
                       e4m3_val(w_sc[col * 8 + k / 16]);
            for (int t = 0; t < NT; ++t) {
                const double err = fabs(ref - out[t * NW + col]);
                if (err > berr) berr = err;
            }
        }
        printf("Test1b (B-side isolate): max_err = %.6g  %s\n", berr, berr < 1e-2 ? "PASS" : "FAIL");
        // also isolate A-side: B = all code 2 -> D[i][j] = sum_k A_val[i][k]
        double aerr = 0;
        for (int t = 0; t < NT; ++t) {
            double ref = 0;
            for (int k = 0; k < KV; ++k)
                ref += (double)e2m1_val(ac1[t * 64 + k / 2] >> (4 * (k & 1))) *
                       e4m3_val(as1[t * 8 + k / 16]);
            // ref = sum_k 1.0 = 128 for every (t,col)
            for (int col = 0; col < NW; ++col) {
                const double err = fabs(128.0 - out[t * NW + col]);
                if (err > aerr) aerr = err;
            }
        }
        printf("  (A-side would need B=1.0; skipped)\n");
        (void)aerr;
        delete[] ac1;
        delete[] as1;
        delete[] g1;
        CK(cudaFree(d_ac1));
        CK(cudaFree(d_as1));
        CK(cudaFree(d_g1));
    }

    // ---- Test 1c: isolate the A-side. B = all e2m1 code 2 (value 1.0). A = random.
    // Then D[i][j] = sum_k A_val[i][k].
    {
        uint8_t* ws1 = new uint8_t[NW * 64];
        uint8_t* wsc1 = new uint8_t[NW * 8];
        uint8_t* wp1 = new uint8_t[NW * 72];
        for (int i = 0; i < NW * 64; ++i) ws1[i] = 0x22;
        for (int i = 0; i < NW * 8; ++i) wsc1[i] = 0x38;
        for (int r = 0; r < NW; ++r)
            for (int grp = 0; grp < 2; ++grp)
                repack_group_wt(ws1 + r * 64 + grp * 32, wsc1 + r * 8 + grp * 4, wp1 + r * 72 + grp * 36);
        uint8_t* d_wp1;
        CK(cudaMalloc(&d_wp1, NW * 72));
        CK(cudaMemcpy(d_wp1, wp1, NW * 72, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0, NT * NW * sizeof(float)));
        test1_kernel<<<1, 256, smem1>>>(d_acodes, d_ascales, d_g, d_wp1, d_out);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out, d_out, NT * NW * sizeof(float), cudaMemcpyDeviceToHost));
        double aerr = 0;
        for (int t = 0; t < NT; ++t) {
            double ref = 0;
            for (int k = 0; k < KV; ++k)
                ref += (double)e2m1_val(a_codes[t * 64 + k / 2] >> (4 * (k & 1))) *
                       e4m3_val(a_scales[t * 8 + k / 16]);
            ref *= g[t];   // epilogue applies the per-token global scale
            for (int col = 0; col < NW; ++col) {
                const double err = fabs(ref - out[t * NW + col]);
                if (err > aerr) aerr = err;
            }
        }
        printf("Test1c (A-side isolate): max_err = %.6g  %s\n", aerr, aerr < 1e-2 ? "PASS" : "FAIL");
        delete[] ws1;
        delete[] wsc1;
        delete[] wp1;
        CK(cudaFree(d_wp1));
    }
    // diagnostics
    {
        printf("  a_codes[0][0..7] = ");
        for (int k = 0; k < 8; ++k) printf("%02x ", a_codes[k]);
        printf("\n  w_seq[0][0..7]  = ");
        for (int k = 0; k < 8; ++k) printf("%02x ", w_seq[k]);
        printf("\n");
        for (int t = 0; t < 4; ++t)
            for (int col = 0; col < 2; ++col) {
                double r = 0;
                for (int k = 0; k < KV; ++k) {
                    const int b = k / 16;
                    r += (double)e2m1_val(a_codes[t * 64 + k / 2] >> (4 * (k & 1))) *
                         e4m3_val(a_scales[t * 8 + b]) *
                         e2m1_val(w_seq[col * 64 + k / 2] >> (4 * (k & 1))) *
                         e4m3_val(w_sc[col * 8 + b]);
                }
                r *= g[t];
                printf("  t=%d col=%d got %.4f ref %.4f\n", t, col, out[t * NW + col], r);
            }
    }

    // ---- Test 2: decode plane shuffle ----
    const int K2 = 2048;
    uint8_t* w2_seq = new uint8_t[K2 / 2];
    uint8_t* w2_sc = new uint8_t[K2 / 16];
    uint8_t* w2_plane = new uint8_t[(K2 / 64) * 36];
    for (int k = 0; k < K2 / 2; ++k) w2_seq[k] = rand() & 0xff;
    for (int b = 0; b < K2 / 16; ++b) w2_sc[b] = 0x38;
    for (int grp = 0; grp < K2 / 64; ++grp)
        repack_group_wt(w2_seq + grp * 32, w2_sc + grp * 4, w2_plane + grp * 36);
    uint8_t *w2_seq_d, *w2_sc_d, *w2_plane_d;
    CK(cudaMalloc(&w2_seq_d, K2 / 2));
    CK(cudaMalloc(&w2_sc_d, K2 / 16));
    CK(cudaMalloc(&w2_plane_d, (K2 / 64) * 36));
    CK(cudaMemcpy(w2_seq_d, w2_seq, K2 / 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w2_sc_d, w2_sc, K2 / 16, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w2_plane_d, w2_plane, (K2 / 64) * 36, cudaMemcpyHostToDevice));

    bool pass2 = true;
    int* d_bad;
    CK(cudaMalloc(&d_bad, sizeof(int)));
    CK(cudaMemset(d_bad, 0, sizeof(int)));
    test2_kernel<<<1, K2 / 32>>>(w2_seq_d, w2_sc_d, w2_plane_d, K2 / 32, d_bad);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int bad = 0;
    CK(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost));
    pass2 = (bad == 0);
    printf("Test2 (decode plane shuffle): %s\n", pass2 ? "PASS" : "FAIL");

    printf("%s\n", (max_err < 1e-2 && pass2) ? "ALL PASS" : "SOME FAIL");
    return 0;
}
