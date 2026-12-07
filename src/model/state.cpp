#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  std::size_t gdn_pool = 0, gdn_records = 0, gdn_control = 0;
  int32_t num_qsa = kQsaCaches;
  std::array<std::size_t, kQsaCaches> kv{}, indexer{};
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t gdn_pool_bytes = 0, kv_bytes = 0, indexer_bytes = 0;
  // RAM tier (PICKLE_RAM_KV): VRAM holds the ring of the newest `hot` pages (a power of two) plus
  // `cache` LRU slots; the host mirror holds every page [0, cap_pages). Tier off: hot = cap_pages,
  // cache = 0 (everything in VRAM).
  std::size_t tier_meta = 0, tier_meta_bytes = 0;  // per-layer table/owner/cursor block
  int32_t hot_pages = 0, cache_pages = 0, cap_pages = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  const std::int32_t cap_pages = cap / kernels::kQsaKvPageTokens;
  Layout l;
  l.cap_pages = cap_pages;
  l.num_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  if (o.ram_tier) {
    std::int32_t hot = std::min(round_capacity(o.ram_hot_tokens) / kernels::kQsaKvPageTokens,
                                cap_pages);
    while (hot & (hot - 1)) hot &= hot - 1;  // ring slots: round down to a power of two
    std::int32_t cache = o.ram_cache_tokens > 0 && hot < cap_pages
                             ? round_capacity(o.ram_cache_tokens) / kernels::kQsaKvPageTokens
                             : 0;
    if (cache == 0) hot = cap_pages;  // no cache: every page stays hot (the tier is a no-op)
    l.hot_pages = hot;
    l.cache_pages = cache;
  } else {
    l.hot_pages = cap_pages;
    l.cache_pages = 0;
  }
  const std::int32_t vram_pages = l.hot_pages + l.cache_pages;
  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  l.gdn_pool = off;    off = align_up(off + l.gdn_pool_bytes);
  l.gdn_records = off; off = align_up(off + kernels::gdn_records_bytes());
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, vram_pages * kernels::kQsaKvPageTokens);
  l.indexer_bytes = kernels::indexer_state_bytes(cap);
  for (int i = 0; i < l.num_qsa; ++i) {
    l.kv[std::size_t(i)] = off;      off = align_up(off + l.kv_bytes);
    l.indexer[std::size_t(i)] = off; off = align_up(off + l.indexer_bytes);
  }
  if (o.ram_tier && l.cache_pages > 0) {
    l.tier_meta_bytes = kernels::qsa_tier_meta_bytes(cap, l.cache_pages);
    l.tier_meta = off;
    off = align_up(off + std::size_t(l.num_qsa) * l.tier_meta_bytes);
  }
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  l.total = off;
  return l;
}

// Byte offset of the ring inside one layer's tier meta block (after table, owner, cursor and the
// touched/done bitmaps; kernels::qsa_tier_meta_bytes reserves it).
std::size_t tier_ring_offset(const Layout& l) {
  return align_up(std::size_t(l.cap_pages) * 4) + align_up(std::size_t(l.cache_pages) * 4) +
         align_up(4) + 2 * align_up(std::size_t((l.cap_pages + 31) / 32) * 4);
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const int32_t hot_tokens = l.hot_pages * kernels::kQsaKvPageTokens;
  const auto planes = kernels::qsa_kv_planes(options.kv_format, hot_tokens);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    for (const auto& p : planes)
      if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(hot_tokens)});
    // Block keys: one 128-wide bf16 row per 4 tokens, after the 16-entry raw-key ring.
    const std::size_t keys = std::size_t(cap / 4) * 128 * 2;
    regions.push_back({l.indexer[std::size_t(i)] + align_up(16 * 128 * 2), keys, keys / std::size_t(cap)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pool_ = kernels::gdn_state_pool_bind(base + l.gdn_pool, l.gdn_pool_bytes, 1);
  gdn_records_ = kernels::gdn_records_bind(base + l.gdn_records, kernels::gdn_records_bytes());
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    const std::int32_t vram_tokens =
        (l.hot_pages + l.cache_pages) * kernels::kQsaKvPageTokens;
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], vram_tokens);
    auto* ix = base + l.indexer[std::size_t(i)];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2));
    if (align_up(16 * 128 * 2) + std::size_t(capacity_ / 4) * 128 * 2 > l.indexer_bytes)
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  // RAM tier (PICKLE_RAM_KV): bind the per-layer page table / slot owners / cursor / ring and the
  // pinned host mirror of every page [0, cap). The mirror is written by the append kernels and
  // gathered into VRAM on demand; reset() re-initialises the table to all "host" (-1).
  const std::int32_t cap_pages = capacity_ / kernels::kQsaKvPageTokens;
  if (options.ram_tier && l.cache_pages > 0) {
    ram_hot_pages_ = l.hot_pages;
    ram_cache_pages_ = l.cache_pages;
    const std::int32_t cold_tokens = capacity_;  // the mirror holds every page (ring + cold)
    ram_mirror_layer_bytes_ = kernels::qsa_kv_layer_bytes(options.kv_format, cold_tokens);
    ram_mirror_ = MappedHostBuffer(ram_mirror_layer_bytes_ * std::size_t(l.num_qsa));
    ram_mirror_device_ = ram_mirror_.device_ptr();
    if (std::getenv("PICKLE_TIER_FILL")) {
        // Debug: sentinel-fill the mirror so never-written pages stay recognisable.
        std::memset(ram_mirror_.data(), 0xCD, ram_mirror_layer_bytes_ * std::size_t(l.num_qsa));
    }
    const std::size_t table_bytes = align_up(std::size_t(cap_pages) * 4);
    const std::size_t owner_bytes = align_up(std::size_t(l.cache_pages) * 4);
    const std::size_t cursor_bytes = align_up(4);
    const std::size_t bitmap_bytes = align_up(std::size_t((cap_pages + 31) / 32) * 4);
    for (int i = 0; i < l.num_qsa; ++i) {
      auto* ring = reinterpret_cast<std::int32_t*>(base_ + l.tier_meta + std::size_t(i) * l.tier_meta_bytes +
                                                   table_bytes + owner_bytes + cursor_bytes +
                                                   2 * bitmap_bytes);
      auto* meta = base_ + l.tier_meta + std::size_t(i) * l.tier_meta_bytes;
      auto* table = reinterpret_cast<std::int32_t*>(meta);
      auto* owner = reinterpret_cast<std::int32_t*>(meta + table_bytes);
      auto* cursor = reinterpret_cast<std::uint32_t*>(meta + table_bytes + owner_bytes);
      auto* touched = reinterpret_cast<std::uint32_t*>(meta + table_bytes + owner_bytes + cursor_bytes);
      auto* done = reinterpret_cast<std::uint32_t*>(meta + table_bytes + owner_bytes +
                                              cursor_bytes + bitmap_bytes);
      auto* mirror = static_cast<unsigned char*>(ram_mirror_device_) +
                     std::size_t(i) * ram_mirror_layer_bytes_;
      const auto mirror_view = kernels::qsa_kv_cache_view(options.kv_format, mirror, cold_tokens);
      qsa_[std::size_t(i)].kv = kernels::qsa_kv_cache_tier(qsa_[std::size_t(i)].kv, table, owner,
                                                           cursor, ring, l.hot_pages, mirror_view);
      qsa_[std::size_t(i)].kv.tier.cache_pages = l.cache_pages;
      qsa_[std::size_t(i)].kv.tier.cap_pages   = cap_pages;
      qsa_[std::size_t(i)].kv.tier.touched     = touched;
      qsa_[std::size_t(i)].kv.tier.done        = done;
    }
  } else {
    ram_hot_pages_ = options.ram_tier ? l.hot_pages : 0;
    ram_cache_pages_ = 0;
  }
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  // RAM tier: table = every logical page "host" (-1), owner = every slot free (-1), cursor = 0.
  // (The walk above zeroed the tier block; overwrite the two -1 arrays and the cursor.)
  const Layout l = layout(options_);
  if (options_.ram_tier && l.cache_pages > 0) {
    const std::size_t table_bytes = align_up(std::size_t(capacity_ / kernels::kQsaKvPageTokens) * 4);
    const std::size_t owner_bytes = align_up(std::size_t(l.cache_pages) * 4);
    for (int i = 0; i < num_qsa_caches_; ++i) {
      auto* meta = base_ + l.tier_meta + std::size_t(i) * l.tier_meta_bytes;
      CUDA_CHECK(cudaMemsetAsync(meta, 0xFF, table_bytes + owner_bytes, stream));
      CUDA_CHECK(cudaMemsetAsync(meta + table_bytes + owner_bytes, 0, 256, stream));
      CUDA_CHECK(cudaMemsetAsync(meta + tier_ring_offset(l), 0xFF, std::size_t(l.hot_pages) * 4, stream));
    }
  }
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer) const {
  return kernels::gdn_recurrent_state(gdn_pool_, 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer) const {
  return kernels::gdn_conv_state(gdn_pool_, 0, gdn_layer);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(3 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  r.push_back({gdn_pool_.recurrent, kernels::gdn_state_slot_recurrent_bytes()});
  r.push_back({gdn_pool_.conv, kernels::gdn_state_slot_conv_bytes()});
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, 16 * 128 * 2});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  return r;
}

std::vector<ModelState::PositionPlane> ModelState::position_planes() const {
  std::vector<PositionPlane> planes;
  for (const PositionRegion& r : position_regions(options_)) planes.push_back({base_ + r.offset, r.bytes_per_token});
  if (ram_mirror_device_ != nullptr) {
    // position_regions() lists, per layer, the KV planes then one block-key plane; mirror_planes()
    // lists, per layer, the same KV planes only. Pair them by layer, not by flat index.
    const Layout l = layout(options_);
    std::size_t nkv = 0;
    for (const auto& p : kernels::qsa_kv_planes(options_.kv_format, l.hot_pages * kernels::kQsaKvPageTokens))
      if (p.bytes) ++nkv;
    const std::size_t per_layer = nkv + 1;
    for (std::size_t i = 0; i < planes.size(); ++i) {
      const std::size_t layer = i / per_layer, j = i % per_layer;
      if (j < nkv) planes[i].mirror = static_cast<int>(layer * nkv + j);
    }
  }
  return planes;
}

std::vector<ModelState::PositionPlane> ModelState::mirror_planes() const {
  std::vector<PositionPlane> planes;
  if (ram_mirror_device_ == nullptr) return planes;
  const Layout l = layout(options_);
  const std::int32_t cold_tokens = capacity_;  // every page (logical page q at mirror page q)
  (void)l;
  const auto vp = kernels::qsa_kv_planes(options_.kv_format, cold_tokens);
  for (int i = 0; i < num_qsa_caches_; ++i) {
    auto* mirror = static_cast<unsigned char*>(ram_mirror_device_) +
                   std::size_t(i) * ram_mirror_layer_bytes_;
    for (const auto& p : vp)
      if (p.bytes) planes.push_back({mirror + p.offset, p.bytes / std::size_t(cold_tokens)});
  }
  return planes;
}

void ModelState::invalidate_cold_pages(cudaStream_t stream) const {
  const Layout l = layout(options_);
  if (options_.ram_tier && l.cache_pages > 0) {
    const std::size_t cap_pages   = std::size_t(capacity_ / kernels::kQsaKvPageTokens);
    const std::size_t hot_pages   = std::size_t(l.hot_pages);
    const std::size_t table_bytes = align_up(cap_pages * 4);
    for (int i = 0; i < num_qsa_caches_; ++i) {
      auto* table = reinterpret_cast<std::int32_t*>(
          base_ + l.tier_meta + std::size_t(i) * l.tier_meta_bytes);
      // Every page is host-only now: no LRU copy and an empty ring (pages written mid-page after
      // this stay cold; pages started from offset 0 claim ring slots again).
      CUDA_CHECK(cudaMemsetAsync(table, 0xFF, table_bytes, stream));
      CUDA_CHECK(cudaMemsetAsync(base_ + l.tier_meta + std::size_t(i) * l.tier_meta_bytes +
                                     tier_ring_offset(l),
                                 0xFF, hot_pages * 4, stream));
    }
  }
}

std::string ModelState::debug_tier_violation() const {
  const Layout l = layout(options_);
  if (!options_.ram_tier || l.cache_pages <= 0) return {};
  const std::size_t cap_pages = std::size_t(capacity_ / kernels::kQsaKvPageTokens);
  const std::size_t hot_pages = std::size_t(l.hot_pages);
  const std::size_t cache     = std::size_t(l.cache_pages);
  const std::size_t table_bytes = align_up(cap_pages * 4);
  const std::size_t owner_bytes = align_up(cache * 4);
  std::vector<std::int32_t> table(cap_pages), owner(cache);
  for (std::size_t i = 0; i < std::size_t(num_qsa_caches_); ++i) {
    auto* meta = base_ + l.tier_meta + i * l.tier_meta_bytes;
    auto* table_p = reinterpret_cast<std::int32_t*>(meta);
    auto* owner_p = reinterpret_cast<std::int32_t*>(meta + table_bytes);
    CUDA_CHECK(cudaMemcpy(table.data(), table_p, cap_pages * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(owner.data(), owner_p, cache * 4, cudaMemcpyDeviceToHost));
    for (std::size_t q = 0; q < cap_pages; ++q) {
      const std::int32_t phys = table[q];
      if (phys >= 0 && !(phys >= std::int32_t(hot_pages) &&
                         phys < std::int32_t(hot_pages + cache) &&
                         owner[phys - hot_pages] == std::int32_t(q))) {
        return "layer " + std::to_string(i) + ": table[" + std::to_string(q) + "]=" +
               std::to_string(phys);
      }
    }
    for (std::size_t s = 0; s < cache; ++s) {
      const std::int32_t q = owner[s];
      // table[q] == -1 is legal: the slot still holds q's bytes but the page was lazily
      // invalidated (the stale owner tag is re-checked at the next eviction).
      if (q >= 0 && table[q] != std::int32_t(hot_pages + s) && table[q] != -1) {
        return "layer " + std::to_string(i) + ": owner[" + std::to_string(s) + "]=" +
               std::to_string(q);
      }
    }
    // Byte check (PICKLE_TIER_BYTES=1): a resident cold page's VRAM slot must equal its mirror
    // page (the LRU may have recycled the slot underneath a stale table entry). Checks the K and
    // V planes.
    static const bool bytes_check = std::getenv("PICKLE_TIER_BYTES") != nullptr;
    if (bytes_check) {
      const std::size_t run_k = std::size_t(2) * kernels::kQsaKvPageTokens *
                                (options_.kv_format == kernels::QsaKvFormat::BF16 ? 512 : 256);
      const std::size_t run_ks = std::size_t(2) * kernels::kQsaKvPageTokens * 2;
      std::vector<unsigned char> a(run_k), b(run_k);
      const unsigned char* mirror_base =
          ram_mirror_device_ ? static_cast<const unsigned char*>(ram_mirror_device_) +
                                   std::size_t(i) * ram_mirror_layer_bytes_
                             : nullptr;
      const std::size_t cold = cap_pages;  // mirror pages (every logical page)
      const unsigned char* mirror_v =
          mirror_base ? mirror_base + cold * (run_k + run_ks) : nullptr;
      const unsigned char* vram_k = static_cast<const unsigned char*>(qsa_[i].kv.k);
      const unsigned char* vram_v = static_cast<const unsigned char*>(qsa_[i].kv.v);
      for (std::size_t q = 0; q < cap_pages; ++q) {
        const std::int32_t phys = table[q];
        if (phys < 0 || !mirror_base) continue;
        CUDA_CHECK(cudaMemcpy(a.data(), vram_k + std::size_t(phys) * run_k, run_k,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), mirror_base + q * run_k, run_k,
                              cudaMemcpyDeviceToHost));
        if (a != b) {
          return "layer " + std::to_string(i) + ": slot K bytes of page " + std::to_string(q) +
                 " (phys " + std::to_string(phys) + ") != mirror";
        }
        CUDA_CHECK(cudaMemcpy(a.data(), vram_v + std::size_t(phys) * run_k, run_k,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), mirror_v + q * run_k, run_k,
                              cudaMemcpyDeviceToHost));
        if (a != b) {
          return "layer " + std::to_string(i) + ": slot V bytes of page " + std::to_string(q) +
                 " (phys " + std::to_string(phys) + ") != mirror";
        }
      }
    }
  }
  return {};
}

std::vector<std::int32_t> ModelState::debug_mirror_sentinel_pages(std::int32_t cache) const {
  std::vector<std::int32_t> out;
  if (ram_mirror_.size() == 0 || cache < 0 || cache >= num_qsa_caches_) return out;
  const Layout l = layout(options_);
  const std::size_t cap_pages = std::size_t(capacity_ / kernels::kQsaKvPageTokens);
  const std::size_t cold      = cap_pages;  // the mirror holds every logical page
  const std::size_t run_k     = std::size_t(2) * kernels::kQsaKvPageTokens * 256;
  const unsigned char* base =
      static_cast<const unsigned char*>(ram_mirror_.data()) + std::size_t(cache) * ram_mirror_layer_bytes_;
  for (std::size_t q = 0; q < cold; ++q) {
    const unsigned char* p = base + q * run_k;
    bool all = true;
    for (std::size_t j = 0; j < run_k && all; ++j) all = (p[j] == 0xCD);
    if (all) out.push_back(static_cast<std::int32_t>(q));
  }
  return out;
}

}  // namespace qwengine::model
