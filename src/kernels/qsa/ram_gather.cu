// RAM-tier gather (PICKLE_RAM_KV): after indexer_score_topk and qsa_kv_append, before
// qsa_attention, copy every cold page the step needs from the pinned host mirror into a free LRU
// slot so attention reads VRAM only. Grid (tokens, kGatherParts): CTA (t, part) handles the pages
// of the selected blocks i == part (mod kGatherParts) of query t plus (part == 0) the tail pages.
// A query entirely inside the hot prefix exits at once.
//
// Two kernels because the residency decisions and the slot mutations cannot race inside one
// kernel: several CTAs share the per-layer table/owner/touched/done state and a plain kernel has
// no grid-wide barrier. Kernel 1 (mark) only reads state and sets the touched bitmap (every cold
// page this layer's queries touch). Kernel 2 (gather) re-derives the miss list from the still
// stable table/owner, then copies misses mirror -> LRU slot and repairs the worklist: the ring
// recycles slots, so a page judged resident can have its slot copied over by another page; a
// touched evictee is re-gathered, an untouched one is lazily invalidated. Each page is processed
// at most once per CTA (done bitmap), so the worklist is bounded; a touched evictee whose
// re-gather was dropped by overflow reads stale bytes (documented worst case, ~cache_pages-long
// eviction chains only). qsa_ram_gather zeroes the bitmaps with a memset first.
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

constexpr int kGatherParts    = 8;    // block lists are split across this many CTAs per query
constexpr int kGatherThreads  = 256;
constexpr int kGatherMaxItems = kGatherParts * 9;  // <= ceil(512/8) blocks + 2 tail pages per CTA
constexpr int kGatherMaxWork  = 4608;  // worklist slack: chain <= touched cold pages (see header)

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
    if (tier.table == nullptr || p < tier.hot_pages * kPagedKVPageSize) return;
    pdl_wait();
    const ItemGeometry g = gather_items(counts, t, part, p);
    for (int i = static_cast<int>(threadIdx.x); i < g.nitems; i += kGatherThreads) {
        const int q = i < g.nblocks
                          ? block_page(selected[static_cast<std::int64_t>(t) * dims::kIndexerTopBlocks +
                                                part + kGatherParts * i])
                          : g.q0 + (i - g.nblocks);
        if (q >= tier.hot_pages) atomicOr(&tier.touched[q >> 5], 1u << (q & 31));
    }
}

// Kernel 2: copy misses mirror -> LRU slot (whole CTA per page) and repair the worklist.
template <QsaKvFormat Format>
__global__ __launch_bounds__(kGatherThreads) void qsa_ram_gather_kernel(
    const QsaKvCache cache, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ positions,
    std::int32_t tokens) {
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int part = static_cast<int>(blockIdx.y);
    if (t >= tokens) return;
    const QsaKvTier& tier = cache.tier;
    const int p = positions[t];
    if (tier.table == nullptr || p < tier.hot_pages * kPagedKVPageSize) return;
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

    const ItemGeometry g = gather_items(counts, t, part, p);

    __shared__ int miss_pages[kGatherMaxItems];
    __shared__ int work[kGatherMaxWork];
    __shared__ int nmiss, nwork;
    __shared__ int q_s, proceed_s, slot_s;

    auto page_of = [&](int i) {
        return i < g.nblocks
                   ? block_page(selected[static_cast<std::int64_t>(t) * dims::kIndexerTopBlocks +
                                 part + kGatherParts * i])
                   : g.q0 + (i - g.nblocks);
    };
    // Re-derive the miss list: mark left table/owner untouched by this CTA, so any eviction a
    // concurrent CTA already performed shows up as owner[slot] != q (or table[q] < 0).
    if (threadIdx.x == 0) nmiss = 0;
    __syncthreads();  // the init must precede every atomicAdd (shared memory starts uninitialised)
    for (int i = static_cast<int>(threadIdx.x); i < g.nitems; i += kGatherThreads) {
        const int q = page_of(i);
        if (q < tier.hot_pages) continue;
        const int s = tier.table[q];
        if (!(s >= 0 && tier.owner[s - tier.hot_pages] == q)) {
            miss_pages[atomicAdd(&nmiss, 1)] = q;
        }
    }
    __syncthreads();

    // Worklist: misses first, then repairs (a touched evictee re-gathers; untouched ones are
    // lazily invalidated). Each page is processed at most once per CTA (done bitmap).
    if (threadIdx.x < nmiss) work[threadIdx.x] = miss_pages[threadIdx.x];
    if (threadIdx.x == 0) nwork = nmiss;
    __syncthreads();
    const int cache_pages = tier.cache_pages;
    while (nwork > 0) {
        if (threadIdx.x == 0) {
            q_s = work[0];
            for (int i = 1; i < nwork; ++i) work[i - 1] = work[i];
            nwork -= 1;
        }
        __syncthreads();
        const int q = q_s;
        if (q < 0) continue;
        if (threadIdx.x == 0) {
            const std::uint32_t m    = 1u << (q & 31);
            const std::uint32_t prev = atomicOr(&tier.done[q >> 5], m);
            proceed_s = (prev & m) == 0u ? 1 : 0;
        }
        __syncthreads();
        if (!proceed_s) continue;
        const int mpag = q - tier.hot_pages;
        if (threadIdx.x == 0) {
            slot_s = static_cast<int>(atomicAdd(tier.cursor, 1u) % static_cast<std::uint32_t>(cache_pages));
        }
        __syncthreads();
        const int slot = slot_s;
        const int phys = tier.hot_pages + slot;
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
            const int old = tier.owner[slot];
            tier.owner[slot] = q;
            tier.table[q]    = phys;
            if (old >= 0 && old != q) {
                const bool was_touched = (tier.touched[old >> 5] >> (old & 31)) & 1u;
                if (was_touched) {
                    // old's slot was stolen: its done bit (if any) must not block a re-gather,
                    // otherwise table[old] keeps pointing at a slot another page now owns.
                    atomicAnd(&tier.done[old >> 5], ~(1u << (old & 31)));
                    if (nwork < kGatherMaxWork) work[nwork++] = old;  // re-gather the evicted page
                } else if (tier.table[old] == phys) {
                    tier.table[old] = -1;  // untouched: lazily invalidate (owner check self-heals)
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void qsa_ram_gather(const QsaKvCache& cache, const int32_t* selected, const int32_t* counts,
                    const int32_t* positions, int32_t tokens, cudaStream_t stream) {
    if (tokens <= 0 || cache.tier.table == nullptr) return;
    const std::size_t bitmap_bytes =
        ((std::size_t(std::max(cache.tier.cap_pages, 0)) + 31) / 32 * 4 + 255) / 256 * 256;
    // Zero this layer's touched/done bitmaps (adjacent; one small memset). Several CTAs share
    // them per layer and cannot clear them race-free inside a kernel.
    CUDA_CHECK(cudaMemsetAsync(cache.tier.touched, 0, 2 * bitmap_bytes, stream));
    const dim3 grid(static_cast<unsigned>(tokens), kGatherParts);
    CUDA_CHECK(pdl_launch(qsa_ram_gather_mark_kernel, grid, dim3(kGatherThreads), 0, stream, cache,
                          selected, counts, positions, tokens));
    switch (cache.format) {
    case QsaKvFormat::K8V4:
        CUDA_CHECK(pdl_launch(qsa_ram_gather_kernel<QsaKvFormat::K8V4>, grid,
                              dim3(kGatherThreads), 0, stream, cache, selected, counts, positions,
                              tokens));
        break;
    case QsaKvFormat::K8V8:
        CUDA_CHECK(pdl_launch(qsa_ram_gather_kernel<QsaKvFormat::K8V8>, grid,
                              dim3(kGatherThreads), 0, stream, cache, selected, counts, positions,
                              tokens));
        break;
    case QsaKvFormat::BF16:
        CUDA_CHECK(pdl_launch(qsa_ram_gather_kernel<QsaKvFormat::BF16>, grid,
                              dim3(kGatherThreads), 0, stream, cache, selected, counts, positions,
                              tokens));
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
