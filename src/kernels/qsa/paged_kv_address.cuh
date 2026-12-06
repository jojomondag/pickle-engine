// Modified for qwengine from cinference:src/ops/kernel/paged_kv_address.cuh @ 383e5db. See NOTICE.
#pragma once

// qwengine serves one sequence, so the page table is the identity: position p lives in physical
// page p >> 6 at page offset p & 63. The PageMajor plane layout [page][head][64][Leading] is kept
// so a real block table could be reintroduced by changing paged_kv_physical_page only.
//
// RAM tier (PICKLE_RAM_KV): pages [0, hot_pages) are the VRAM hot prefix (identity); every page
// >= hot_pages lives in a pinned mapped host mirror and is gathered into a VRAM LRU cache slot on
// demand. QsaKvTier.table maps a logical page to its physical page (-1 = host only); the physical
// page index is the SAME index space the plane offsets use: [0, hot_pages) = hot prefix pages,
// [hot_pages, hot_pages + cache_pages) = LRU cache slots. attention resolves every key page
// through paged_kv_resolve_page; append writes hot pages to VRAM and cold pages to the mirror
// (plus their resident slot when they own one).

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
    std::int32_t* table = nullptr;       // device [cap_pages]: logical page -> physical page (-1 host)
    std::int32_t* owner = nullptr;        // device [cache_pages]: slot -> logical page it holds (-1 free)
    std::uint32_t* cursor = nullptr;      // device [1]: allocation cursor (atomicAdd, wraps mod cache_pages)
    std::int32_t hot_pages = 0;           // logical pages [0, hot) are the VRAM hot prefix
    std::int32_t cache_pages = 0;         // LRU slot count (VRAM pages [hot, hot + cache))
    std::int32_t cap_pages = 0;           // total logical pages (capacity / 64)
    std::uint32_t* touched = nullptr;     // device [(cap+31)/32]: cold pages this step's queries touch
    std::uint32_t* done = nullptr;        // device [(cap+31)/32]: cold pages gathered this step (per CTA)
    // Mapped-pinned host mirror planes (device pointers; page q >= hot lives at page q - hot).
    void* mirror_k = nullptr;
    void* mirror_v = nullptr;
    void* mirror_k_scale = nullptr;
    void* mirror_v_scale = nullptr;
};

// Physical page of `position` under the tier: identity for the hot prefix and for all-VRAM
// caches, table[q] for cold pages (guaranteed resident when attention reads it: the gather kernel
// runs first in the stream and covers every selected and tail page).
__device__ __forceinline__ std::int32_t paged_kv_resolve_page(const QsaKvTier& tier,
                                                              std::int32_t position) {
    const std::int32_t q = position >> kPagedKVPageShift;
    if (tier.table == nullptr || q < tier.hot_pages) return q;
    return tier.table[q];
}

// Attention-side resolve that never reads a stolen slot: a cold page whose LRU slot is not (or no
// longer) its own -- the chunk's touched set exceeded cache_pages, so the gather ring recycled the
// slot before attention ran -- is read zero-copy from the pinned host mirror instead (page index
// q - hot_pages there, `host` = true). Resident pages and the hot prefix resolve as before.
__device__ __forceinline__ std::int32_t paged_kv_resolve_page_host(const QsaKvTier& tier,
                                                                   std::int32_t position,
                                                                   bool& host) {
    const std::int32_t q = position >> kPagedKVPageShift;
    host = false;
    if (tier.table == nullptr || q < tier.hot_pages) return q;
    const std::int32_t s = tier.table[q];
    if (s >= tier.hot_pages && tier.owner[s - tier.hot_pages] == q) return s;
    host = true;
    return q - tier.hot_pages;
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
