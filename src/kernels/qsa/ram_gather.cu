// RAM-tier gather (PICKLE_RAM_KV): after indexer_score_topk and qsa_kv_append, before
// qsa_attention, copy every cold page the step needs from the pinned host mirror into a free LRU
// slot so attention reads VRAM only.
//
// Kernel 1 (mark) is per-token: grid (tokens, kGatherParts); CTA (t, part) marks the touched
// bitmap with every cold page its query's selected blocks (i == part mod kGatherParts) plus, for
// part == 0, the tail pages [nb*4, p] resolve to, unless the page sits in the VRAM ring (the
// newest hot_pages pages). The touched bitmap IS the set the layer's attention needs.
//
// Kernel 2 (gather) is bitmap-driven: a FIXED grid of kGatherGrid CTAs per layer; CTA c owns the
// touched words [c*wpc, (c+1)*wpc) and seeds its worklist with every touched cold page that is a
// miss, then copies misses mirror -> LRU slot. The cursor is reset by the launcher (one memset
// covers cursor + touched + done), so slot order is deterministic within a step. Seeds are bounded
// by kGatherSeedMax per wave (an overflow re-scans; gathered pages are resident by then).
//
// Eviction: the ring recycles slots, so a page gathered early can have its slot stolen before
// attention reads it. There is NO in-kernel repair chain — with a cache smaller than the working
// set the chain re-gathers evictees in a cycle that never ends (measured: >29 min prefill at pos
// 250K with a 16K-token cache; the old per-token kernel terminated only via its 4608-slot array
// cap). Instead the kernel runs a second pass that re-derives the misses (pages whose slots were
// stolen) and re-gathers them once: the last gatherers keep the newest slots, pages evicted in the
// second pass read stale bytes (documented worst case, same class as the old design's overflow).
// Each page is processed at most once per pass (the done bitmap), so the work is bounded by
// 2 x touched-cold-pages. qsa_ram_gather zeroes the bitmaps with a memset first.
//
// History: the first version re-derived the miss list per (token, part) CTA — 32768 CTAs per layer
// per prefill chunk, each with an O(nwork^2) array shift per worklist pop and a repair chain. The
// bitmap design does the same work in kGatherGrid CTAs with O(1) seed pops.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/qsa/paged_kv_address.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace qwengine::kernels {
namespace {

constexpr int kGatherParts    = 8;    // mark kernel: block lists split across this many CTAs per query
constexpr int kGatherThreads  = 256;
constexpr int kGatherGrid     = 128;   // gather kernel: fixed CTAs per layer (touched-bitmap slices)
constexpr int kGatherSeedMax  = 2048;  // seed buffer cap per CTA per wave
constexpr int kGatherWaves    = 8;     // seed-overflow re-scan cap
constexpr int kGatherPasses   = 2;     // pass 0 gathers; pass 1 re-derives stolen-slot misses once

// Bytes of one page's contiguous run inside each plane (k, k_scale, v, v_scale).
struct PageRunBytes {
    std::int64_t k, k_scale, v, v_scale;
};

constexpr PageRunBytes page_run_bytes(QsaKvFormat format) {
    switch (format) {
    case QsaKvFormat::K8V4: return {2 * 64 * 256, 2 * 64 * 2, 2 * 64 * 128, 2 * 64 * 16};
    case QsaKvFormat::K8V8: return {2 * 64 * 256, 2 * 64 * 2, 2 * 64 * 256, 2 * 64 * 2};
    case QsaKvFormat::BF16: return {2 * 64 * 512, 0, 2 * 64 * 512, 0};
    }
    return {};
}

// Item geometry shared by both kernels (see gather_item_page above for the split).
struct ItemGeometry {
    int nblocks, q0, nitems;
};

// A selected block id covers positions [b*4, b*4+4); the KV page is 64 tokens, so a block never
// crosses a page boundary and its page is (b << 2) >> 6 == b >> 4 (16 blocks per page). Attention
// resolves it exactly that way (sel[i>>2] * kBlock + (i&3) >> 6).
__device__ __forceinline__ int block_page(int block) { return (block << 2) >> kPagedKVPageShift; }

__device__ __forceinline__ ItemGeometry gather_items(const std::int32_t* counts, int t, int part,
                                                     int p) {
    const int nb    = (p + 1) / 4;
    const int count = counts[t];
    ItemGeometry g;
    g.nblocks = count > part ? (count - part + kGatherParts - 1) / kGatherParts : 0;
    g.q0      = (nb * 4) >> kPagedKVPageShift;
    const int q1    = p >> kPagedKVPageShift;
    g.nitems  = g.nblocks + (part == 0 ? std::max(0, q1 - g.q0 + 1) : 0);
    return g;
}

// Kernel 1: mark every cold page this layer's queries touch (read-only on table/owner).
__global__ __launch_bounds__(kGatherThreads) void qsa_ram_gather_mark_kernel(
    const QsaKvCache cache, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ positions,
    std::int32_t tokens) {
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int part = static_cast<int>(blockIdx.y);
    if (t >= tokens) return;
    const QsaKvTier& tier = cache.tier;
    const int p = positions[t];
    if (tier.table == nullptr) return;
    pdl_wait();  // append (ring claims of this step) is complete
    const ItemGeometry g = gather_items(counts, t, part, p);
    for (int i = static_cast<int>(threadIdx.x); i < g.nitems; i += kGatherThreads) {
        const int q = i < g.nblocks
                          ? block_page(selected[static_cast<std::int64_t>(t) * dims::kIndexerTopBlocks +
                                                part + kGatherParts * i])
                          : g.q0 + (i - g.nblocks);
        if (!paged_kv_ring_hot(tier, q)) atomicOr(&tier.touched[q >> 5], 1u << (q & 31));
    }
}

// Kernel 2: bitmap-driven copy of every touched cold page that is a miss (whole CTA per page),
// with eviction repair. Grid: kGatherGrid CTAs; CTA c owns touched words [c*wpc, (c+1)*wpc).
template <QsaKvFormat Format>
__global__ __launch_bounds__(kGatherThreads) void qsa_ram_gather_kernel(
    const QsaKvCache cache) {
    pdl_trigger();
    const QsaKvTier& tier = cache.tier;
    if (tier.table == nullptr) return;
    pdl_wait();  // mark (touched bits) and append (mirror writes) are complete.

    constexpr PageRunBytes runs = page_run_bytes(Format);
    const std::uint8_t* __restrict__ src[4] = {
        static_cast<const std::uint8_t*>(tier.mirror_k),
        static_cast<const std::uint8_t*>(tier.mirror_k_scale),
        static_cast<const std::uint8_t*>(tier.mirror_v),
        static_cast<const std::uint8_t*>(tier.mirror_v_scale)};
    const std::int64_t src_run[4] = {runs.k, runs.k_scale, runs.v, runs.v_scale};
    const std::uint8_t* __restrict__ dst[4] = {
        static_cast<const std::uint8_t*>(cache.k), static_cast<const std::uint8_t*>(cache.k_scale),
        static_cast<const std::uint8_t*>(cache.v), static_cast<const std::uint8_t*>(cache.v_scale)};

    __shared__ int seeds[kGatherSeedMax];
    __shared__ int nseed_s, q_s, slot_s;

    const int w_all = (tier.cap_pages + 31) / 32;
    // Slice by the LAUNCHED grid: the launcher shrinks it for small steps (decode/verify), and a
    // kGatherGrid-based slice then left every word past gridDim.x * wpc unscanned (no cold page
    // past ~32 x 8 x wpc was ever gathered in decode -> attention read stale slots).
    const int nct   = static_cast<int>(gridDim.x);
    const int wpc   = (w_all + nct - 1) / nct;
    const int w0    = static_cast<int>(blockIdx.x) * wpc;
    const int w1    = std::min(w0 + wpc, w_all);

    for (int pass = 0; pass < kGatherPasses; ++pass) {
        for (int wave = 0; wave < kGatherWaves; ++wave) {
            if (threadIdx.x == 0) nseed_s = 0;
            __syncthreads();
            // Seed: every touched cold page in my words that is a miss.
            bool overflow = false;
            for (int w = w0 + static_cast<int>(threadIdx.x); w < w1; w += kGatherThreads) {
                std::uint32_t bits = tier.touched[w];
                while (bits != 0u) {
                    const int b = __ffs(bits) - 1;
                    bits       &= bits - 1;
                    const int q = w * 32 + b;
                    if (paged_kv_ring_hot(tier, q)) continue;  // newest pages: VRAM ring
                    // table/owner may have been written by another CTA earlier in this launch
                    // (pass 0's gathers): __ldcg reads L2, past any stale L1 line.
                    const int s = __ldcg(&tier.table[q]);
                    if (s >= 0 && __ldcg(&tier.owner[s - tier.hot_pages]) == q) continue;  // resident
                    const int n = atomicAdd(&nseed_s, 1);
                    if (n < kGatherSeedMax) seeds[n] = q;
                    else overflow = true;
                }
            }
            __syncthreads();
            // Process the seeds. No done-bitmap dedup: each page's bit lives in exactly one CTA's
            // word slice, so a page is seeded at most once per wave, and a page re-seeded after an
            // eviction (later wave or pass 1) MUST be re-gathered — the done bit would block it.
            const int nseed = nseed_s;
            int si = 0;
            while (true) {
                if (threadIdx.x == 0) {
                    if (si < nseed) q_s = seeds[si++];
                    else q_s = -1;
                }
                __syncthreads();
                const int q = q_s;
                if (q < 0) break;
                if (threadIdx.x == 0)
                    slot_s = static_cast<int>(atomicAdd(tier.cursor, 1u) %
                                              static_cast<std::uint32_t>(tier.cache_pages));
                __syncthreads();
                const int slot = slot_s;
                const int phys = tier.hot_pages + slot;
                const int mpag = q;  // the mirror holds every logical page at its own index
#pragma unroll
                for (int plane = 0; plane < 4; ++plane) {
                    const std::int64_t n   = src_run[plane] / 16;
                    const std::int64_t so  = static_cast<std::int64_t>(mpag) * src_run[plane];
                    const std::int64_t dof = static_cast<std::int64_t>(phys) * src_run[plane];
                    for (std::int64_t j = threadIdx.x; j < n; j += kGatherThreads) {
                        reinterpret_cast<int4*>(const_cast<std::uint8_t*>(dst[plane]) + dof)[j] =
                            reinterpret_cast<const int4*>(src[plane] + so)[j];
                    }
                }
                if (threadIdx.x == 0) {
                    tier.owner[slot] = q;
                    tier.table[q]    = phys;
                }
                __syncthreads();
            }
            // Make this CTA's table/owner writes visible to the other CTAs before the next wave or
            // pass re-reads them (pass 1 re-derives misses stolen during pass 0).
            __threadfence();
            if (!overflow) break;
            // Seed overflow: re-scan. Gathered pages are resident now (their slots may have been
            // stolen again — the re-scan re-derives misses, so they retry); dropped seeds retry.
        }
    }
}

}  // namespace

void qsa_ram_gather(const QsaKvCache& cache, const int32_t* selected, const int32_t* counts,
                    const int32_t* positions, int32_t tokens, cudaStream_t stream) {
    if (tokens <= 0 || cache.tier.table == nullptr) return;
    const std::size_t bitmap_bytes =
        ((std::size_t(std::max(cache.tier.cap_pages, 0)) + 31) / 32 * 4 + 255) / 256 * 256;
    // Zero this layer's touched/done bitmaps (contiguous in the tier meta; one memset). The cursor
    // is NOT reset: it persists across steps so the LRU recycles slots globally (the old kernel's
    // behaviour) — resetting it made every step re-gather into slots 0..N and steal the previous
    // step's resident pages.
    CUDA_CHECK(cudaMemsetAsync(cache.tier.touched, 0, 2 * bitmap_bytes, stream));
    const dim3 mark_grid(static_cast<unsigned>(tokens), kGatherParts);
    CUDA_CHECK(pdl_launch(qsa_ram_gather_mark_kernel, mark_grid, dim3(kGatherThreads), 0, stream,
                          cache, selected, counts, positions, tokens));
    // Scale the gather grid with the step size: a decode step (T=1) touches few pages, and a fixed
    // 128-CTA grid spends more on launch/scan overhead than the copies (measured +6%/step at 250K
    // vs the old per-token kernel's +2.6%). tokens*2 keeps ~1 CTA per 2 touched pages while the
    // per-CTA seed list stays short; prefill (T large) still gets the full kGatherGrid.
    const unsigned gather_grid_n = std::min<unsigned>(
        kGatherGrid, std::max<unsigned>(8u, static_cast<unsigned>(tokens) * 2u));
    const dim3 gather_grid(gather_grid_n);
    switch (cache.format) {
    case QsaKvFormat::K8V4:
        CUDA_CHECK(pdl_launch(qsa_ram_gather_kernel<QsaKvFormat::K8V4>, gather_grid,
                              dim3(kGatherThreads), 0, stream, cache));
        break;
    case QsaKvFormat::K8V8:
        CUDA_CHECK(pdl_launch(qsa_ram_gather_kernel<QsaKvFormat::K8V8>, gather_grid,
                              dim3(kGatherThreads), 0, stream, cache));
        break;
    case QsaKvFormat::BF16:
        CUDA_CHECK(pdl_launch(qsa_ram_gather_kernel<QsaKvFormat::BF16>, gather_grid,
                              dim3(kGatherThreads), 0, stream, cache));
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels