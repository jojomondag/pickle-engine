// QSA indexer: query/block-key preparation with a raw-key ring, block scoring (bf16 MMA) and
// exact top-512 block selection (radix select, ties -> lower block id).
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qwengine::kernels {
namespace {

// ---------------------------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------------------------
constexpr int kPrepareWarps        = 8;
constexpr int kSingleCtaMaxTokens  = 16;
constexpr int kIdxRotaryPairs      = 16;                // lanes 0..15: dims 0..31; 16..31: 32..63

// RMSNorm (eps 1e-6, FP32 multiplier) of one 128-wide row held as pairs (lane, lane + 32), BF16
// rounding, then NeoX RoPE of dims [0, 64) (the step-0 pairs) at `position`, BF16 rounding.
__device__ __forceinline__ void idx_norm_rope_row(float2 (&x)[2], const float2* weight,
                                                  std::int32_t position, int mrope_idx,
                                                  const std::int32_t* __restrict__ mrope_pos,
                                                  std::int32_t mrope_ld, std::int32_t rope_delta,
                                                  int lane, __nv_bfloat162 (&out)[2]) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s) sum = __fadd_rn(sum, __fmaf_rn(x[s].x, x[s].x, __fmul_rn(x[s].y, x[s].y)));
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kIdxDim) + qsa::kEps);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const float2 w = weight[lane + 32 * s];
        out[s]         = __floats2bfloat162_rn(x[s].x * inv * w.x, x[s].y * inv * w.y);
    }
    const int frequency = 2 * (lane & (kIdxRotaryPairs - 1));
    float s0, c0, s1, c1;
    qsa_rope_sincos(
        qsa_rope_position(position, mrope_idx, frequency, mrope_pos, mrope_ld, rope_delta),
        frequency, &s0, &c0);
    qsa_rope_sincos(
        qsa_rope_position(position, mrope_idx, frequency + 1, mrope_pos, mrope_ld, rope_delta),
        frequency + 1, &s1, &c1);
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kIdxRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kIdxRotaryPairs));
    const bool first_half = lane < kIdxRotaryPairs;
    const float2 rx =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 ry =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rx.x, ry.x) : __floats2bfloat162_rn(rx.y, ry.y);
}

// Row `row` of the prepare work list: rows [0, 4T) are query rows (token-major, head-minor), rows
// [4T, 4T + blocks) are the batch's completed blocks starting at block p0 / 4.
__device__ __forceinline__ void prepare_row(int row, const __nv_bfloat16* __restrict__ idx,
                                            std::int32_t p0, std::int32_t tokens,
                                            const std::int32_t* __restrict__ mrope_pos,
                                            std::int32_t mrope_ld, std::int32_t rope_delta,
                                            const float2* __restrict__ q_norm,
                                            const float2* __restrict__ k_norm,
                                            const __nv_bfloat16* __restrict__ ring,
                                            __nv_bfloat16* __restrict__ block_keys,
                                            __nv_bfloat16* __restrict__ q_idx, int lane) {
    const int query_rows = tokens * qsa::kIdxHeads;
    if (row < query_rows) {
        const int token = row / qsa::kIdxHeads;
        const int head  = row % qsa::kIdxHeads;
        const auto* src = reinterpret_cast<const __nv_bfloat162*>(
            idx + static_cast<std::int64_t>(token) * qsa::kIdxLd + head * qsa::kIdxDim);
        float2 x[2] = {__bfloat1622float2(src[lane]), __bfloat1622float2(src[lane + 32])};
        __nv_bfloat162 out[2];
        idx_norm_rope_row(x, q_norm, p0 + token, token, mrope_pos, mrope_ld, rope_delta, lane, out);
        auto* dst = reinterpret_cast<__nv_bfloat162*>(q_idx + static_cast<std::int64_t>(row) *
                                                                  qsa::kIdxDim);
        dst[lane]      = out[0];
        dst[lane + 32] = out[1];
        return;
    }
    const int block       = p0 / qsa::kBlock + (row - query_rows);
    const int block_end   = (p0 + tokens) / qsa::kBlock;
    if (block >= block_end) return;
    float2 sum[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
#pragma unroll
    for (int j = 0; j < qsa::kBlock; ++j) {
        const int position = block * qsa::kBlock + j;
        const __nv_bfloat16* raw =
            position >= p0 ? idx + static_cast<std::int64_t>(position - p0) * qsa::kIdxLd +
                                 qsa::kIdxHeads * qsa::kIdxDim
                           : ring + (position % qsa::kRing) * qsa::kIdxDim;
        const auto* raw2 = reinterpret_cast<const __nv_bfloat162*>(raw);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float2 v = __bfloat1622float2(raw2[lane + 32 * s]);
            sum[s].x       = __fadd_rn(sum[s].x, v.x);
            sum[s].y       = __fadd_rn(sum[s].y, v.y);
        }
    }
    // mean in FP32, rounded to BF16 (HF: key_groups.float().mean(1).to(bf16)).
    float2 x[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        x[s] = __bfloat1622float2(__floats2bfloat162_rn(sum[s].x * 0.25f, sum[s].y * 0.25f));
    }
    __nv_bfloat162 out[2];
    const int blk_pos       = block * qsa::kBlock;
    const int blk_mrope_idx = (blk_pos >= p0) ? (blk_pos - p0) : tokens;
    idx_norm_rope_row(x, k_norm, blk_pos, blk_mrope_idx, mrope_pos, mrope_ld, rope_delta, lane,
                      out);
    auto* dst = reinterpret_cast<__nv_bfloat162*>(block_keys +
                                                  static_cast<std::int64_t>(block) * qsa::kIdxDim);
    dst[lane]      = out[0];
    dst[lane + 32] = out[1];
}

// Ring update: slot p % 16 <- raw key of p for the batch's last min(T, 16) positions.
// 16 threads copy one 256-byte row.
__device__ __forceinline__ void ring_update(const __nv_bfloat16* __restrict__ idx, std::int32_t p0,
                                            std::int32_t tokens, __nv_bfloat16* __restrict__ ring,
                                            int thread, int threads) {
    const int first = max(0, tokens - qsa::kRing);
    const int units = (tokens - first) * 16;
    for (int u = thread; u < units; u += threads) {
        const int token = first + u / 16;
        const int chunk = u % 16;
        const int4 value = load_vec<int4>(idx + static_cast<std::int64_t>(token) * qsa::kIdxLd +
                                          qsa::kIdxHeads * qsa::kIdxDim + chunk * 8);
        store_vec(ring + ((p0 + token) % qsa::kRing) * qsa::kIdxDim + chunk * 8, value);
    }
}

// SingleCta: one CTA processes every row, then (after a barrier that orders the ring reads before
// the writes) updates the ring. Otherwise every CTA processes kPrepareWarps rows and the ring is
// updated by indexer_ring_update_kernel afterwards. Programmatic dependents (pdl.cuh): they wait
// before touching anything, and read idx through coherent loads.
template <bool SingleCta>
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, const float2* __restrict__ q_norm,
    const float2* __restrict__ k_norm, __nv_bfloat16* __restrict__ ring,
    __nv_bfloat16* __restrict__ block_keys, __nv_bfloat16* __restrict__ q_idx) {
    pdl_trigger();
    pdl_wait();
    idx                           = pdl_coherent(idx);
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p0         = positions[0];
    const std::int32_t rope_delta = rope_delta_dev != nullptr ? *rope_delta_dev : 0;
    const int rows                = tokens * qsa::kIdxHeads + (p0 + tokens) / qsa::kBlock - p0 / qsa::kBlock;
    if constexpr (SingleCta) {
        for (int row = warp; row < rows; row += kPrepareWarps) {
            prepare_row(row, idx, p0, tokens, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                        block_keys, q_idx, lane);
        }
        __syncthreads();
        ring_update(idx, p0, tokens, ring, static_cast<int>(threadIdx.x), kPrepareWarps * 32);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kPrepareWarps + warp;
        if (row < rows) {
            prepare_row(row, idx, p0, tokens, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                        block_keys, q_idx, lane);
        }
    }
}

__global__ __launch_bounds__(256) void indexer_ring_update_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, __nv_bfloat16* __restrict__ ring) {
    pdl_trigger();
    pdl_wait();
    ring_update(pdl_coherent(idx), positions[0], tokens, ring, static_cast<int>(threadIdx.x), 256);
}

// ---------------------------------------------------------------------------------------------
// Score: scores[t][b] = sum_h relu(q[t][h] . k[b]) / sqrt(128), FP32 from bf16 m16n8k16 MMA.
// One CTA = 4 warps = 16 query tokens (warp w: tokens 4w..4w+3, its 16 MMA rows are the 16
// contiguous q_idx rows token*4 + head) x `tiles_per_cta` tiles of 64 blocks, double buffered.
// ---------------------------------------------------------------------------------------------
constexpr int kScoreWarps      = 4;
constexpr int kScoreTokens     = 16;
constexpr int kScoreTileBlocks = 64;
constexpr int kScoreStride     = qsa::kIdxDim + 8;  // halves; 272-byte rows avoid ldmatrix conflicts
constexpr int kQueryChunk      = 256;
constexpr float kScoreDivisor  = 11.313708498984761f;  // float(sqrt(128))

// Scores workspace row stride: padded to 4 floats so the select kernel can load float4.
constexpr int score_ld(int max_blocks) { return (max_blocks + 3) & ~3; }

__device__ __forceinline__ void score_load_tile(__nv_bfloat16* tile,
                                                const __nv_bfloat16* __restrict__ block_keys,
                                                int tile_begin, int valid_blocks, int thread) {
    constexpr int kChunks = kScoreTileBlocks * qsa::kIdxDim / 8;  // 16-byte chunks
#pragma unroll
    for (int i = 0; i < kChunks / (kScoreWarps * 32); ++i) {
        const int chunk = thread + i * kScoreWarps * 32;
        const int row   = chunk / (qsa::kIdxDim / 8);
        const int col   = (chunk % (qsa::kIdxDim / 8)) * 8;
        const int block = tile_begin + row;
        const bool ok   = block < valid_blocks;
        const __nv_bfloat16* src =
            block_keys + static_cast<std::int64_t>(ok ? block : 0) * qsa::kIdxDim + col;
        cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
    }
}

__global__ __launch_bounds__(kScoreWarps * 32) void indexer_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, std::int32_t tokens, std::int32_t max_blocks,
    std::int32_t tiles_per_cta, float* __restrict__ scores, std::int32_t ld) {
    __shared__ alignas(16) __nv_bfloat16 tiles[2][kScoreTileBlocks * kScoreStride];
    pdl_trigger();
    pdl_wait();
    q_idx                = pdl_coherent(q_idx);
    block_keys           = pdl_coherent(block_keys);
    const int thread     = static_cast<int>(threadIdx.x);
    const int warp       = thread >> 5;
    const int lane       = thread & 31;
    const int token_base = static_cast<int>(blockIdx.y) * kScoreTokens;
    // Highest block count among this CTA's queries; all-dense CTAs have nothing to score.
    const int last_token = min(tokens, token_base + kScoreTokens) - 1;
    const int nb_max     = min(max_blocks, (positions[last_token] + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;
    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last  = min(tile_first + tiles_per_cta, (nb_max + kScoreTileBlocks - 1) /
                                                                kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    // A fragments (16 rows x 128) straight from global: rows token*4 + head are contiguous.
    const int warp_token = token_base + warp * 4;
    const bool warp_active = warp_token < tokens;
    const int g = lane >> 2;
    const int c = lane & 3;
    unsigned a[8][4];
    {
        const int row0   = warp_token * qsa::kIdxHeads + g;
        const int row1   = row0 + 8;
        const bool ok0   = row0 < tokens * qsa::kIdxHeads;
        const bool ok1   = row1 < tokens * qsa::kIdxHeads;
        const auto* q0   = reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(row0) * qsa::kIdxDim);
        const auto* q1   = reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(row1) * qsa::kIdxDim);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col = ks * 8 + c;  // in bf16 pairs
            a[ks][0] = ok0 ? q0[col] : 0u;
            a[ks][1] = ok1 ? q1[col] : 0u;
            a[ks][2] = ok0 ? q0[col + 4] : 0u;
            a[ks][3] = ok1 ? q1[col + 4] : 0u;
        }
    }

    score_load_tile(tiles[0], block_keys, tile_first * kScoreTileBlocks, nb_max, thread);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) {
            score_load_tile(tiles[stage ^ 1], block_keys, (tile + 1) * kScoreTileBlocks, nb_max,
                            thread);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (warp_active) {
            const __nv_bfloat16* t = tiles[stage];
#pragma unroll
            for (int np = 0; np < kScoreTileBlocks / 16; ++np) {  // pairs of n-tiles
                float acc[2][4] = {};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int key = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int col = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(t + key * kScoreStride + col));
                    mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[ks][0], a[ks][1],
                             a[ks][2], a[ks][3], b0, b1);
                    mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[ks][0], a[ks][1],
                             a[ks][2], a[ks][3], b2, b3);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = fmaxf(acc[h][i], 0.0f);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
                    }
                    if ((lane & 12) == 0) {
                        const int block = tile * kScoreTileBlocks + np * 16 + h * 8 + 2 * c;
                        const int t0    = warp_token + (lane >> 4);
                        const int t1    = t0 + 2;
                        if (block < nb_max) {  // nb_max is even-safe: guard each column
                            const bool two = block + 1 < nb_max;
                            if (t0 < tokens) {
                                float* dst = scores + static_cast<std::int64_t>(t0) * ld + block;
                                if (two && ((ld & 1) == 0)) {
                                    *reinterpret_cast<float2*>(dst) =
                                        make_float2(__fdiv_rn(v[0], kScoreDivisor), __fdiv_rn(v[1], kScoreDivisor));
                                } else {
                                    dst[0] = __fdiv_rn(v[0], kScoreDivisor);
                                    if (two) dst[1] = __fdiv_rn(v[1], kScoreDivisor);
                                }
                            }
                            if (t1 < tokens) {
                                float* dst = scores + static_cast<std::int64_t>(t1) * ld + block;
                                if (two && ((ld & 1) == 0)) {
                                    *reinterpret_cast<float2*>(dst) =
                                        make_float2(__fdiv_rn(v[2], kScoreDivisor), __fdiv_rn(v[3], kScoreDivisor));
                                } else {
                                    dst[0] = __fdiv_rn(v[2], kScoreDivisor);
                                    if (two) dst[1] = __fdiv_rn(v[3], kScoreDivisor);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Select: one CTA per query; exact top-512 of the (score, -block id) keys, emitted ascending.
// A single CTA walking ~25K scores several times is instruction bound, so the common path touches
// every score once: 512 evenly spaced samples give a conservative threshold t (the r-th largest
// sample, r sized so ~2x512 scores are expected at or above it), one pass compacts the scores >= t
// into shared memory, and the exact radix select, tie-break and ordering run on those candidates.
// Whenever at least 512 scores are >= t the top 512 are all candidates, so the result is exact;
// if fewer than 512 land there, a warp's 256-slot segment overflows, or nb > 65536 (contexts above
// 256K), the CTA falls back to a radix select over all scores with an order-preserving emission.
// ---------------------------------------------------------------------------------------------
constexpr int kSelectThreads = 512;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kCandidates    = 4096;
constexpr int kSelectBatch   = 8;  // independent loads in flight per thread

// QW_SEL_PROF=1: per-phase cycle counts of the select kernel (thread 0 of each CTA atomically
// adds clock64 deltas; the destructor prints them). Phases: sample+threshold, compaction, radix,
// tie-break/count, emission; identity (nb <= 512), fallback and common calls counted separately.
// Slots: 0 calls, 1 total, 2 sample_thr, 3 compact, 4 radix, 5 tie_or_count, 6 emit, 7 identity,
// 8 fallback, 9 common, 10 common-fail too-few, 11 common-fail overflow.
struct SelProf {
    bool on = false;
    bool cleared = false;
    unsigned long long* dev = nullptr;
    SelProf() {
        on = std::getenv("QW_SEL_PROF") != nullptr;
        if (on) cudaMalloc(&dev, 12 * sizeof(unsigned long long));
    }
    ~SelProf() {
        if (!on) return;
        unsigned long long h[12] = {};
        cudaMemcpy(h, dev, sizeof(h), cudaMemcpyDeviceToHost);
        const double ghz = 2.0;  // approximate; compare phase RATIOS, not absolutes
        std::printf("QW_SEL_PROF: calls=%llu total=%.0f sample_thr=%.0f compact=%.0f radix=%.0f "
                    "tie_or_count=%.0f emit=%.0f identity=%llu fallback=%llu common=%llu "
                    "fail_few=%llu fail_of=%llu\n",
                    h[0], double(h[1]) / (1000.0 * ghz), double(h[2]) / (1000.0 * ghz),
                    double(h[3]) / (1000.0 * ghz), double(h[4]) / (1000.0 * ghz),
                    double(h[5]) / (1000.0 * ghz), double(h[6]) / (1000.0 * ghz), h[7], h[8], h[9],
                    h[10], h[11]);
    }
};
SelProf& sel_prof() {
    static SelProf p;
    return p;
}

constexpr int kBitmapWords    = 8192;  // ascending emission via a block bitmap: nb <= 262144 (1M tokens)

struct SelectShared {
    int histogram[256];
    int digit[3];
    std::uint32_t sample[kSelectThreads];
    std::uint32_t cand_key[kCandidates];  // compaction fills [0, n); the rest key 0
    int cand_id[kCandidates];
    int cand_count;
    unsigned bitmap[kBitmapWords];
    int warp_count[kSelectWarps + 1];
    int warp_gt[kSelectWarps];
    int warp_eq[kSelectWarps];
};

// Result of an MSB-first radix select for the `want`-th largest of n keys: keys whose masked value
// exceeds `prefix` are above it; `want` of the `bucket` keys whose masked value equals `prefix`
// complete the top set (want == bucket when the bucket is taken whole and the select stopped early).
struct RadixResult {
    std::uint32_t prefix;
    std::uint32_t mask;
    int want;
    int bucket;
};

// `visit(fn)` must call fn(key, valid) for every key assigned to the calling thread, the same
// number of times on every lane of a warp (the histogram update uses warp collectives).
template <class Visit>
__device__ RadixResult radix_select(int want, Visit visit, SelectShared& sh) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    RadixResult r{0u, 0u, want, 0};
    for (int i = thread; i < 256; i += kSelectThreads) sh.histogram[i] = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        visit([&](std::uint32_t key, bool valid) {
            const bool match      = valid && (key & r.mask) == r.prefix;
            const unsigned active = __ballot_sync(kFullWarpMask, match);
            if (match) {
                const int digit      = static_cast<int>((key >> shift) & 255u);
                const unsigned peers = __match_any_sync(active, digit);
                if ((__ffs(peers) - 1) == lane) atomicAdd(&sh.histogram[digit], __popc(peers));
            }
        });
        __syncthreads();
        // Warp 0 finds the digit holding the want-th largest key (lane l owns digits 255-8l ..
        // 248-8l, so its exclusive prefix counts the keys in larger digits) and clears the
        // histogram for the next pass.
        if (thread < 32) {
            int h[8];
            int local = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                h[b] = sh.histogram[255 - (lane * 8 + b)];
                local += h[b];
            }
            int inclusive = local;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                if (lane >= offset) inclusive += v;
            }
            int greater = inclusive - local;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (greater < r.want && greater + h[b] >= r.want) {
                    sh.digit[0] = 255 - (lane * 8 + b);
                    sh.digit[1] = greater;
                    sh.digit[2] = h[b];
                }
                greater += h[b];
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) sh.histogram[255 - (lane * 8 + b)] = 0;
        }
        __syncthreads();
        const int digit = sh.digit[0];
        r.want -= sh.digit[1];
        r.bucket = sh.digit[2];
        r.prefix |= static_cast<std::uint32_t>(digit) << shift;
        r.mask |= 255u << shift;
        if (r.bucket == r.want) break;  // the whole bucket is taken
    }
    return r;
}

__global__ __launch_bounds__(kSelectThreads) void indexer_select_kernel(
    const float* __restrict__ scores, std::int32_t max_blocks, std::int32_t ld,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected,
    std::int32_t* __restrict__ counts, int prof_on, unsigned long long* prof_buf,
    long long* dbg, int dbg_token, float* rowdump, int force_fb, int do_dump) {
    static_assert(kSelectThreads * 16 == kBitmapWords, "sixteen bitmap words per thread");
    __shared__ SelectShared sh;
    pdl_trigger();
    pdl_wait();
    scores           = pdl_coherent(scores);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    const int warp   = thread >> 5;
    const int token  = static_cast<int>(blockIdx.x);
    const int nb     = min(max_blocks, (positions[token] + 1) / qsa::kBlock);
    std::int32_t* out = selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks;
    const bool prof    = prof_on != 0 && thread == 0;
    const long long c0   = prof ? clock64() : 0;
    if (nb <= qsa::kTopBlocks) {
        for (int i = thread; i < nb; i += kSelectThreads) out[i] = i;
        if (thread == 0) counts[token] = nb;
        if (prof) {
            atomicAdd(&prof_buf[0], 1ULL);
            atomicAdd(&prof_buf[1], clock64() - c0);
            atomicAdd(&prof_buf[7], 1ULL);
        }
        return;
    }
    if (thread == 0) counts[token] = qsa::kTopBlocks;
    const float* row  = scores + static_cast<std::int64_t>(token) * ld;  // 16-byte aligned rows
    if (dbg_token == token && rowdump != nullptr && do_dump) {
        if (thread == 0) {
            float cg166, cg209, cg210;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(cg166) : "l"(row + 166));
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(cg209) : "l"(row + 209));
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(cg210) : "l"(row + 210));
            std::printf("QW_SEL_HEAD_ONEFIRED tok %d pos %d nb %d r166 %f (cg %f) r209 %f (cg %f) r210 %f (cg %f)\n", token, positions[token], nb, row[166], cg166, row[209], cg209, row[210], cg210);
        }
        for (int i = thread; i < nb; i += kSelectThreads) rowdump[i] = row[i];
        if (thread == 0 && nb == 513) {
            std::printf("QW_SEL_HEAD_ROWRAW tok %d nb %d r166 %f r209 %f r210 %f r360 %f r397 %f\n",
                        token, nb, row[166], row[209], row[210], row[360], row[397]);
        }
    }
    auto global_key   = [&](int i) -> std::uint32_t { return ordered_score_bits(row[i]); };
    const unsigned lower_lanes = (1u << lane) - 1u;

    // ---- Threshold from samples (every score is a candidate when they all fit).
    std::uint32_t threshold = 0;
    if (nb > kCandidates) {
        sh.sample[thread] = global_key(static_cast<int>((static_cast<std::int64_t>(thread) * nb) / kSelectThreads));
        __syncthreads();
        // The r-th largest of the 512 samples, r sized for ~2x512 expected candidates at ANY
        // depth (the old +8 margin let E[candidates] grow with depth). The global-counter
        // compaction below absorbs score clustering, so a small candidate set is safe.
        const int rank = min(kSelectThreads, static_cast<int>((2LL * qsa::kTopBlocks * kSelectThreads + nb - 1) / nb) + 8);
        threshold = radix_select(rank, [&](auto&& fn) { fn(sh.sample[thread], true); }, sh).prefix;
    }
    const long long c1 = prof ? clock64() : 0;

    // ---- Compact the candidates (key >= threshold) into the shared candidate list. One atomic
    // counter hands out slots: no per-warp cap, so clustered high scores cannot overflow a single
    // segment (the per-warp 256-slot cap sent 79% of tokens to the fallback at 250K). Unused slots
    // keep key 0, below every score key (scores are >= +0, key >= 0x80000000), so with >= 512
    // real candidates they can never reach the selection.
    for (int i = thread; i < kCandidates; i += kSelectThreads) sh.cand_key[i] = 0u;
    if (thread == 0) sh.cand_count = 0;
    __syncthreads();
    // Rows are padded to a multiple of 4 floats: lane loads 4 consecutive scores per access.
    const int vectors = (nb + 3) / 4;
    for (int base = warp * 32; base < vectors; base += kSelectThreads * kSelectBatch) {
        float4 v[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi = base + j * kSelectThreads + lane;
            v[j]         = vi < vectors ? load_vec<float4>(row + 4 * vi) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi     = base + j * kSelectThreads + lane;
            const float e[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i            = 4 * vi + k;
                const std::uint32_t kv = ordered_score_bits(e[k]);
                if (i < nb && kv >= threshold) {
                    const int slot = atomicAdd(&sh.cand_count, 1);
                    if (slot < kCandidates) {
                        sh.cand_key[slot] = kv;
                        sh.cand_id[slot]  = i;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (dbg_token == token && nb == 513) {
        for (int o = thread; o < kCandidates; o += kSelectThreads) {
            const int id = sh.cand_id[o];
            if (id == 166 || id == 209 || id == 210 || id == 360 || id == 397) {
                std::printf("QW_SEL_HEAD_CAND tok %d slot %d id %d key 0x%08x\n", token, o, id, sh.cand_key[o]);
            }
        }
    }
    const int candidates = min(sh.cand_count, kCandidates);
    const bool overflow  = sh.cand_count > kCandidates;
    const long long c2   = prof ? clock64() : 0;

    if (prof && (candidates < qsa::kTopBlocks || overflow)) {
        atomicAdd(&prof_buf[candidates < qsa::kTopBlocks ? 10 : 11], 1ULL);
    }
    if (!force_fb && candidates >= qsa::kTopBlocks && !overflow && nb <= kBitmapWords * 32) {
        // Bound the visit by the real candidate count: `candidates` comes from shared memory, so
        // every thread runs the same number of iterations (the radix visit's ballot/match_any
        // collectives need that). At shallow depths the candidate set is ~2x512, so this is 1-3
        // iterations instead of the fixed 8 over all kCandidates slots.
        const RadixResult r = radix_select(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int base = 0; base < candidates; base += kSelectThreads) {
                    const int i = base + thread;
                    fn(i < candidates ? sh.cand_key[i] : 0u, i < candidates);
                }
            },
            sh);
        const long long c3 = prof ? clock64() : 0;
        if (dbg_token == token && thread == 0) {
            std::printf("QW_SEL_HEAD_RADIX tok %d nb=%d prefix=0x%x mask=0x%x want=%d bucket=%d cands=%d\n",
                        token, nb, r.prefix, r.mask, r.want, r.bucket, candidates);
            if (nb == 513) {
                for (int o = 0; o < kCandidates; ++o) {
                    if ((sh.cand_key[o] & r.mask) == r.prefix) {
                        std::printf("QW_SEL_HEAD_CLASS slot %d id %d key 0x%08x\n", o, sh.cand_id[o], sh.cand_key[o]);
                    }
                }
            }
        }
        // Bits are only ever set for block ids < nb, so only the first (nb+31)/32 words are used:
        // clearing and emitting the whole 8192-word bitmap was fixed cost at every depth.
        const int words_needed = (nb + 31) / 32;
        for (int i = thread; i < words_needed; i += kSelectThreads) sh.bitmap[i] = 0u;
        __syncthreads();
        for (int c = thread; c < candidates; c += kSelectThreads) {
            const std::uint32_t key = sh.cand_key[c] & r.mask;
            bool take               = key > r.prefix;
            if (key == r.prefix) {
                if (r.want == r.bucket) {
                    take = true;
                } else {  // exact score ties: the lowest block ids win
                    const int id = sh.cand_id[c];
                    int rank     = 0;
                    for (int o = 0; o < kCandidates; ++o) {
                        rank += (sh.cand_key[o] & r.mask) == r.prefix && sh.cand_id[o] < id;
                    }
                    if (dbg_token == token && nb == 513) {
                        std::printf("QW_SEL_HEAD_RANK tok %d id %d rank %d want %d bucket %d\n",
                                    token, id, rank, r.want, r.bucket);
                    }
                    take = rank < r.want;
                }
            }
            if (take) atomicOr(&sh.bitmap[sh.cand_id[c] >> 5], 1u << (sh.cand_id[c] & 31));
        }
        const long long c4 = prof ? clock64() : 0;
        if (dbg_token == token && thread == 0) {
            dbg[0] = nb; dbg[1] = static_cast<long long>(threshold);
            dbg[2] = candidates; dbg[3] = static_cast<long long>(overflow);
            dbg[4] = static_cast<long long>(r.prefix); dbg[5] = static_cast<long long>(r.mask);
            dbg[6] = r.want; dbg[7] = r.bucket;
        }
        __syncthreads();
        // Ascending emission: thread t owns bitmap words [16t, 16t + 16); an exclusive scan of the
        // per-thread bit counts gives each thread its first output slot. Threads beyond
        // words_needed own nothing and contribute zero bits to the scan.
        constexpr int kWordsPerThread = kBitmapWords / kSelectThreads;
        const int my_words = min(kWordsPerThread, max(0, words_needed - thread * kWordsPerThread));
        unsigned words[kWordsPerThread];
        int bits = 0;
        for (int k = 0; k < my_words; ++k) {
            words[k] = sh.bitmap[thread * kWordsPerThread + k];
            bits += __popc(words[k]);
        }
        int inclusive = bits;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
            if (lane >= offset) inclusive += v;
        }
        if (lane == 31) sh.warp_count[warp] = inclusive;
        __syncthreads();
        int slot = inclusive - bits;
        for (int w = 0; w < warp; ++w) slot += sh.warp_count[w];
        for (int k = 0; k < my_words; ++k) {
            unsigned word = words[k];
            while (word != 0u) {
                const int b = __ffs(word) - 1;
                out[slot++] = (thread * kWordsPerThread + k) * 32 + b;
                word &= word - 1u;
            }
        }
        if (prof) {
            const long long c5 = clock64();
            atomicAdd(&prof_buf[0], 1ULL);
            atomicAdd(&prof_buf[1], c5 - c0);
            atomicAdd(&prof_buf[2], c1 - c0);
            atomicAdd(&prof_buf[3], c2 - c1);
            atomicAdd(&prof_buf[4], c3 - c2);
            atomicAdd(&prof_buf[5], c4 - c3);
            atomicAdd(&prof_buf[6], c5 - c4);
            atomicAdd(&prof_buf[9], 1ULL);
        }
        return;
    }

    // ---- Fallback: radix select over every score, then an order-preserving emission. Warp w owns
    // the contiguous range [w*segment, (w+1)*segment); per-warp totals give each warp its output
    // offset and equal-rank base, then warps emit with ballots only.
    const RadixResult r = radix_select(
        qsa::kTopBlocks,
        [&](auto&& fn) {
            for (int base = 0; base < nb; base += kSelectThreads * kSelectBatch) {
                std::uint32_t keys[kSelectBatch];
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) {
                    const int i = base + j * kSelectThreads + thread;
                    keys[j]     = i < nb ? global_key(i) : 0u;
                }
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) fn(keys[j], base + j * kSelectThreads + thread < nb);
            }
        },
        sh);
    const long long c3 = prof ? clock64() : 0;
    const int segment = (((nb + kSelectWarps - 1) / kSelectWarps) + 31) & ~31;
    const int begin   = warp * segment;
    const int end     = min(nb, begin + segment);
    int gt = 0, eq = 0;
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        std::uint32_t keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (global_key(i) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            gt += __popc(__ballot_sync(kFullWarpMask, i < end && keys[j] > r.prefix));
            eq += __popc(__ballot_sync(kFullWarpMask, i < end && keys[j] == r.prefix));
        }
    }
    if (lane == 0) {
        sh.warp_gt[warp] = gt;
        sh.warp_eq[warp] = eq;
    }
    __syncthreads();
    int eq_rank = 0, slot = 0;
    for (int w = 0; w < warp; ++w) {
        slot += sh.warp_gt[w] + min(sh.warp_eq[w], max(0, r.want - eq_rank));
        eq_rank += sh.warp_eq[w];
    }
    const long long c4 = prof ? clock64() : 0;
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        std::uint32_t keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (global_key(i) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i              = base + 32 * j + lane;
            const bool is_eq         = i < end && keys[j] == r.prefix;
            const unsigned eq_bits   = __ballot_sync(kFullWarpMask, is_eq);
            const bool take          = i < end && (keys[j] > r.prefix ||
                                          (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r.want));
            const unsigned take_bits = __ballot_sync(kFullWarpMask, take);
            if (take) out[slot + __popc(take_bits & lower_lanes)] = i;
            eq_rank += __popc(eq_bits);
            slot += __popc(take_bits);
        }
    }
    if (prof) {
        const long long c5 = clock64();
        atomicAdd(&prof_buf[0], 1ULL);
        atomicAdd(&prof_buf[1], c5 - c0);
        atomicAdd(&prof_buf[2], c1 - c0);
        atomicAdd(&prof_buf[3], c2 - c1);
        atomicAdd(&prof_buf[4], c3 - c2);
        atomicAdd(&prof_buf[5], c4 - c3);
        atomicAdd(&prof_buf[6], c5 - c4);
        atomicAdd(&prof_buf[8], 1ULL);
    }
}

}  // namespace

size_t indexer_state_bytes(int32_t capacity_tokens) {
    const std::size_t blocks = static_cast<std::size_t>(capacity_tokens) / qsa::kBlock;
    return (qsa::kRing + blocks) * qsa::kIdxDim * sizeof(__nv_bfloat16);
}

void indexer_prepare(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                     const float* q_norm, const float* k_norm, __nv_bfloat16* ring,
                     __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream,
                     const int32_t* mrope_pos, int32_t mrope_ld, const int32_t* rope_delta_dev) {
    if (tokens <= 0) return;
    const auto* qn = reinterpret_cast<const float2*>(q_norm);
    const auto* kn = reinterpret_cast<const float2*>(k_norm);
    if (tokens <= kSingleCtaMaxTokens) {
        CUDA_CHECK(pdl_launch(indexer_prepare_kernel<true>, dim3(1), dim3(kPrepareWarps * 32), 0, stream,
                              idx, positions, tokens, mrope_pos, mrope_ld, rope_delta_dev, qn, kn,
                              ring, block_keys, q_idx));
    } else {
        const int max_rows = tokens * qsa::kIdxHeads + tokens / qsa::kBlock + 1;
        const int grid     = (max_rows + kPrepareWarps - 1) / kPrepareWarps;
        CUDA_CHECK(pdl_launch(indexer_prepare_kernel<false>, dim3(grid), dim3(kPrepareWarps * 32), 0,
                              stream, idx, positions, tokens, mrope_pos, mrope_ld, rope_delta_dev,
                              qn, kn, ring, block_keys, q_idx));
        CUDA_CHECK(pdl_launch(indexer_ring_update_kernel, dim3(1), dim3(256), 0, stream, idx,
                              positions, tokens, ring));
    }
    CUDA_CHECK(cudaGetLastError());
}

size_t indexer_score_workspace_bytes(int32_t tokens, int32_t max_blocks) {
    const std::size_t rows = static_cast<std::size_t>(std::min(tokens, kQueryChunk));
    return rows * static_cast<std::size_t>(score_ld(std::max(max_blocks, 0))) * sizeof(float);
}

void indexer_score_launch(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                          const int32_t* positions, int32_t tokens, int32_t max_blocks,
                          void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_launch: negative max_blocks");
    if (std::getenv("QW_SEL_DBG")) {
        static int once = 0;
        std::printf("QW_SEL_%s_SCORE max_blocks %d kTopBlocks %d need %d\n", "HEAD",
                    max_blocks, qsa::kTopBlocks, (int)(max_blocks > qsa::kTopBlocks));
    }
    if (max_blocks <= qsa::kTopBlocks) return;  // selection is the identity; nothing to score
    if (workspace_bytes < indexer_score_workspace_bytes(tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_launch: workspace too small");
    }
    auto* scores          = static_cast<float*>(workspace);
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    for (int begin = 0; begin < tokens; begin += kQueryChunk) {
        const int chunk = std::min(kQueryChunk, tokens - begin);
        const int tiles_per_cta = chunk <= kScoreTokens ? 2 : 8;
        const dim3 grid(static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                        static_cast<unsigned>((chunk + kScoreTokens - 1) / kScoreTokens));
        CUDA_CHECK(pdl_launch(indexer_score_kernel, grid, dim3(kScoreWarps * 32), 0, stream,
                              static_cast<const __nv_bfloat16*>(
                                  q_idx + static_cast<std::int64_t>(begin) * qsa::kIdxHeads * qsa::kIdxDim),
                              static_cast<const __nv_bfloat16*>(block_keys), positions + begin, chunk,
                              max_blocks, tiles_per_cta, scores, ld));
        CUDA_CHECK(cudaGetLastError());
    }
}

void indexer_select_launch(const void* scores, int32_t max_blocks, const int32_t* positions,
                           int32_t tokens, int32_t* selected, int32_t* counts, cudaStream_t stream) {
    if (tokens <= 0) return;
    auto& sp   = sel_prof();
    static long long* dbg_dev = [] {
        const char* d = std::getenv("QW_SEL_DBG");
        if (!d) return (long long*)nullptr;
        long long* p = nullptr;
        cudaMalloc(&p, 16 * sizeof(long long));
        cudaMemset(p, 0, 16 * sizeof(long long));
        return p;
    }();
    const int dbg_token = [] {
        const char* d = std::getenv("QW_SEL_DBG");
        return d ? std::atoi(d) : -1;
    }();
    static float* rowdump = [] {
        if (std::getenv("QW_SEL_DBG") == nullptr) return (float*)nullptr;
        float* p = nullptr;
        cudaMalloc(&p, 300000 * sizeof(float));
        return p;
    }();
    static const int force_fb = std::getenv("QW_SEL_FORCE_FB") != nullptr ? 1 : 0;
    const int ld      = score_ld(max_blocks);
    const int prof_on = (sp.on && tokens <= 32) ? 1 : 0;  // decode-width calls only
    if (sp.on && !sp.cleared) {
        CUDA_CHECK(cudaMemsetAsync(sp.dev, 0, 12 * sizeof(unsigned long long), stream));
        sp.cleared = true;
    }
    static int dump_once = 0;
    const int do_dump = (rowdump && dump_once++ == 0) ? 1 : 0;
    for (int begin = 0; begin < tokens; begin += kQueryChunk) {
        const int chunk = std::min(kQueryChunk, tokens - begin);
        CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(chunk), dim3(kSelectThreads), 0, stream,
                              static_cast<const float*>(scores), max_blocks, ld, positions + begin,
                              selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks,
                              counts + begin, prof_on, sp.dev, dbg_dev, dbg_token, rowdump, force_fb, do_dump));
        CUDA_CHECK(cudaGetLastError());
    }
    if (dbg_dev && dbg_token >= 0) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        long long h[16] = {};
        cudaMemcpy(h, dbg_dev, 16 * sizeof(long long), cudaMemcpyDeviceToHost);
        std::printf("QW_SEL_DBG tok %d: nb=%lld thr=%lld cand=%lld of=%lld prefix=0x%llx mask=0x%llx want=%d bucket=%d\n",
                    dbg_token, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        if (rowdump && h[0] > 0) {
            const int nb = static_cast<int>(h[0]);
            std::vector<float> row(nb);
            cudaMemcpy(row.data(), rowdump, nb * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<std::pair<std::uint32_t, int>> keys(nb);
            for (int i = 0; i < nb; ++i) {
                float v = row[i];
                if (v == 0.0f) v = 0.0f;
                std::uint32_t bits;
                std::memcpy(&bits, &v, 4);
                keys[i] = {(bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u), i};
            }
            std::sort(keys.begin(), keys.end(), [](auto& a, auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::printf("QW_SEL_TRUTH 512th key=0x%08x 513th key=0x%08x\n", keys[511].first, keys[512].first);
            std::printf("QW_SEL_TRUTH top512:");
            for (int i = 0; i < 512; ++i) std::printf(" %d", keys[i].second);
            std::printf("\n");
        }
    }
}

void indexer_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                        const int32_t* positions, int32_t tokens, int32_t max_blocks,
                        void* workspace, size_t workspace_bytes, int32_t* selected,
                        int32_t* counts, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk: negative max_blocks");
    const bool need_scores = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk: workspace too small");
    }
    // Interleave score+select per query subchunk: the scores workspace holds only
    // kQueryChunk rows and every subchunk rewrites rows 0..chunk-1, so select for
    // subchunk j must run before score for subchunk j+1 overwrites them. (Running
    // indexer_score_launch then indexer_select_launch back-to-back would leave every
    // select reading the LAST subchunk's scores.)
    auto* scores          = static_cast<float*>(workspace);
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    auto& sp   = sel_prof();
    static long long* dbg_dev = [] {
        const char* d = std::getenv("QW_SEL_DBG");
        if (!d) return (long long*)nullptr;
        long long* p = nullptr;
        cudaMalloc(&p, 16 * sizeof(long long));
        cudaMemset(p, 0, 16 * sizeof(long long));
        return p;
    }();
    const int dbg_token = [] {
        const char* d = std::getenv("QW_SEL_DBG");
        return d ? std::atoi(d) : -1;
    }();
    static float* rowdump = [] {
        if (std::getenv("QW_SEL_DBG") == nullptr) return (float*)nullptr;
        float* p = nullptr;
        cudaMalloc(&p, 300000 * sizeof(float));
        return p;
    }();
    static const int force_fb = std::getenv("QW_SEL_FORCE_FB") != nullptr ? 1 : 0;
    const int prof_on = (sp.on && tokens <= 32) ? 1 : 0;  // decode-width calls only
    if (sp.on && !sp.cleared) {
        CUDA_CHECK(cudaMemsetAsync(sp.dev, 0, 12 * sizeof(unsigned long long), stream));
        sp.cleared = true;
    }
    static int dump_once = 0;
    static int verify_seen = 0;
    int do_dump = 0;
    if (rowdump) {
        if (tokens == 8)      do_dump = (verify_seen++ == 0) ? 1 : 0;  // first verify (T=8)
        else if (tokens != 1) do_dump = (dump_once++ == 0) ? 1 : 0;    // first prefill
    }
    for (int begin = 0; begin < tokens; begin += kQueryChunk) {
        const int chunk = std::min(kQueryChunk, tokens - begin);
        if (need_scores) {
            const int tiles_per_cta = chunk <= kScoreTokens ? 2 : 8;
            const dim3 grid(static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                            static_cast<unsigned>((chunk + kScoreTokens - 1) / kScoreTokens));
            CUDA_CHECK(pdl_launch(indexer_score_kernel, grid, dim3(kScoreWarps * 32), 0, stream,
                                  static_cast<const __nv_bfloat16*>(
                                      q_idx + static_cast<std::int64_t>(begin) * qsa::kIdxHeads * qsa::kIdxDim),
                                  static_cast<const __nv_bfloat16*>(block_keys), positions + begin, chunk,
                                  max_blocks, tiles_per_cta, scores, ld));
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(chunk), dim3(kSelectThreads), 0, stream,
                              static_cast<const float*>(scores), max_blocks, ld, positions + begin,
                              selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks,
                              counts + begin, prof_on, sp.dev, dbg_dev, dbg_token, rowdump, force_fb, do_dump));
        CUDA_CHECK(cudaGetLastError());
    }
    if (dbg_dev && dbg_token >= 0) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        long long h[16] = {};
        cudaMemcpy(h, dbg_dev, 16 * sizeof(long long), cudaMemcpyDeviceToHost);
        std::printf("QW_SEL_DBG tok %d: nb=%lld thr=%lld cand=%lld of=%lld prefix=0x%llx mask=0x%llx want=%d bucket=%d\n",
                    dbg_token, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        if (rowdump && h[0] > 0) {
            const int nb = static_cast<int>(h[0]);
            std::vector<float> row(nb);
            cudaMemcpy(row.data(), rowdump, nb * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<std::pair<std::uint32_t, int>> keys(nb);
            for (int i = 0; i < nb; ++i) {
                float v = row[i];
                if (v == 0.0f) v = 0.0f;
                std::uint32_t bits;
                std::memcpy(&bits, &v, 4);
                keys[i] = {(bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u), i};
            }
            std::sort(keys.begin(), keys.end(), [](auto& a, auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::printf("QW_SEL_TRUTH 512th key=0x%08x 513th key=0x%08x\n", keys[511].first, keys[512].first);
            std::printf("QW_SEL_TRUTH top512:");
            for (int i = 0; i < 512; ++i) std::printf(" %d", keys[i].second);
            std::printf("\n");
        }
    }
}

}  // namespace qwengine::kernels
