// Modified for qwengine from cinference:src/ops/kernel/paged_kv_address.cuh @ 383e5db. See NOTICE.
#pragma once

// qwengine serves one sequence, so the page table is the identity: position p lives in physical
// page p >> 6 at page offset p & 63. The PageMajor plane layout [page][head][64][Leading] is kept
// so a real block table could be reintroduced by changing paged_kv_physical_page only.
//
// RAM tier (PICKLE_RAM_KV): the NEWEST pages live in a VRAM ring of hot_pages slots (a power of
// two); logical page q may own ring slot q & (hot_pages - 1), QsaKvTier.ring says which page
// does. Every page is ALSO written to a pinned mapped host mirror (page q at mirror page q), so a
// page that falls out of the ring (overwritten by page q + hot_pages) is still complete in RAM.
// Older pages are gathered on demand into a VRAM LRU cache slot (QsaKvTier.table/owner) by the
// gather kernel, or read zero-copy from the mirror when their slot was stolen. Physical page
// index space of the VRAM planes: [0, hot_pages) = ring slots, [hot_pages, hot_pages +
// cache_pages) = LRU slots. attention resolves every key page through paged_kv_resolve_page_host.

#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

inline constexpr int kPagedKVPageSize  = 64;
inline constexpr int kPagedKVPageShift = 6;
inline constexpr int kPagedKVPageMask  = kPagedKVPageSize - 1;

static_assert(kPagedKVPageSize == (1 << kPagedKVPageShift));

__device__ __forceinline__ std::int32_t paged_kv_physical_page(std::int32_t position) {
    return position >> kPagedKVPageShift;
}

// Residency + LRU bookkeeping of the RAM tier. `table == nullptr` means all-VRAM (identity): every
// consumer then resolves pages with paged_kv_physical_page and never touches the other fields.
struct QsaKvTier {
    std::int32_t* table = nullptr;       // device [cap_pages]: logical page -> LRU physical page (-1 none)
    std::int32_t* owner = nullptr;        // device [cache_pages]: LRU slot -> logical page it holds (-1 free)
    std::uint32_t* cursor = nullptr;      // device [1]: allocation cursor (atomicAdd, wraps mod cache_pages)
    std::int32_t* ring = nullptr;         // device [hot_pages]: ring slot -> logical page it holds (-1 none)
    std::int32_t hot_pages = 0;           // ring slots (power of two): the newest pages stay in VRAM
    std::int32_t cache_pages = 0;         // LRU slot count (VRAM pages [hot, hot + cache))
    std::int32_t cap_pages = 0;           // total logical pages (capacity / 64)
    std::uint32_t* touched = nullptr;     // device [(cap+31)/32]: cold pages this step's queries touch
    std::uint32_t* done = nullptr;        // device [(cap+31)/32]: cold pages gathered this step (per CTA)
    // Mapped-pinned host mirror planes (device pointers; logical page q lives at mirror page q).
    void* mirror_k = nullptr;
    void* mirror_v = nullptr;
    void* mirror_k_scale = nullptr;
    void* mirror_v_scale = nullptr;
};

// Ring slot of logical page q (hot_pages is a power of two).
__device__ __forceinline__ std::int32_t paged_kv_ring_slot(const QsaKvTier& tier, std::int32_t q) {
    return q & (tier.hot_pages - 1);
}

// Is logical page q in the VRAM ring right now?
__device__ __forceinline__ bool paged_kv_ring_hot(const QsaKvTier& tier, std::int32_t q) {
    return tier.ring[paged_kv_ring_slot(tier, q)] == q;
}

// Attention-side resolve that never reads a stolen slot: a page in the ring resolves to its ring
// slot; an older page that owns an LRU slot resolves to it; any other page (never gathered, or its
// slot was recycled by the gather ring before attention ran because the chunk's touched set
// exceeded cache_pages) is read zero-copy from the pinned host mirror (mirror page q, `host` =
// true). All-VRAM caches (table == nullptr) resolve by identity.
__device__ __forceinline__ std::int32_t paged_kv_resolve_page_host(const QsaKvTier& tier,
                                                                   std::int32_t position,
                                                                   bool& host) {
    const std::int32_t q = position >> kPagedKVPageShift;
    host = false;
    if (tier.table == nullptr) return q;
    const std::int32_t r = paged_kv_ring_slot(tier, q);
    if (tier.ring[r] == q) return r;
    const std::int32_t s = tier.table[q];
    if (s >= tier.hot_pages && tier.owner[s - tier.hot_pages] == q) return s;
    host = true;
    return q;
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_page_head_offset(std::int32_t physical_page,
                                                                  std::int32_t head) {
    return static_cast<std::int64_t>(LeadingExtent) * kPagedKVPageSize *
           (static_cast<std::int64_t>(head) +
            static_cast<std::int64_t>(HeadExtent) * physical_page);
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(std::int32_t physical_page, std::int32_t head, std::int32_t page_offset,
                        std::int32_t leading) {
    return paged_kv_page_head_offset<LeadingExtent, HeadExtent>(physical_page, head) +
           static_cast<std::int64_t>(LeadingExtent) * page_offset + leading;
}

// Offset of element `leading` of `head` at absolute `position` (identity page table).
template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_position_offset(std::int32_t head,
                                                                 std::int32_t position,
                                                                 std::int32_t leading) {
    return paged_kv_element_offset<LeadingExtent, HeadExtent>(
        paged_kv_physical_page(position), head, position & kPagedKVPageMask, leading);
}

} // namespace qwengine::kernels
