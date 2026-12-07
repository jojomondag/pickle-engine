#include "engine/conversation_cache.h"

#include "engine/kv_persist.h"
#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace qwengine::engine {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr double kMiB = double(1 << 20);
constexpr double kGiB = double(1ull << 30);

std::vector<void*> chunk_pointers(const std::vector<std::unique_ptr<PinnedHostBuffer>>& chunks) {
    std::vector<void*> out;
    out.reserve(chunks.size());
    for (const auto& c : chunks) out.push_back(c->data());
    return out;
}

} // namespace

std::size_t ConversationCache::Parked::bytes() const noexcept {
    std::size_t total = chunks.size() * kChunkBytes;
    for (const auto& e : entries) total += e.buffer->size();
    return total;
}

std::size_t ConversationCache::used_bytes() const noexcept {
    std::size_t total = 0;
    for (const Parked& c : parked_) total += c.bytes();
    return total;
}

std::size_t ConversationCache::held_bytes() const noexcept {
    std::size_t total = chunk_bytes_allocated_;
    for (const auto& b : spare_) total += b->size();
    for (const Parked& c : parked_) {
        for (const auto& e : c.entries) total += e.buffer->size();
    }
    return total;
}

ConversationCache::Parked* ConversationCache::find(std::uint64_t id) noexcept {
    for (Parked& c : parked_) {
        if (c.id == id) return &c;
    }
    return nullptr;
}

ConversationCache::Match ConversationCache::best_match(std::span<const std::int32_t> prompt) const {
    Match best;
    std::vector<std::int32_t> positions;
    for (const Parked& c : parked_) {
        const std::size_t lcp = common_prefix(c.seq, prompt);
        positions.clear();
        for (const auto& e : c.entries) positions.push_back(e.position);
        const auto index = select_snapshot(positions, lcp, prompt.size());
        if (index && positions[*index] > best.position) {
            best = Match{c.id, positions[*index]};
        }
    }
    return best;
}

void ConversationCache::add_pool(std::vector<std::unique_ptr<PinnedHostBuffer>> chunks,
                                 std::vector<std::unique_ptr<PinnedHostBuffer>> spares) {
    for (auto& c : chunks) {
        if (!c || c->size() != kChunkBytes) continue;
        pool_.push_back(std::move(c));
        chunk_bytes_allocated_ += kChunkBytes;
    }
    for (auto& b : spares) {
        if (b) spare_.push_back(std::move(b));
    }
    trim_pool();
}

std::unique_ptr<PinnedHostBuffer> ConversationCache::take_chunk() {
    if (!pool_.empty()) {
        auto c = std::move(pool_.back());
        pool_.pop_back();
        return c;
    }
    auto c = std::make_unique<PinnedHostBuffer>(kChunkBytes);
    chunk_bytes_allocated_ += kChunkBytes;
    return c;
}

std::unique_ptr<PinnedHostBuffer> ConversationCache::take_spare(std::size_t bytes) {
    for (auto it = spare_.begin(); it != spare_.end(); ++it) {
        if ((*it)->size() == bytes) {
            auto b = std::move(*it);
            spare_.erase(it);
            return b;
        }
    }
    return std::make_unique<PinnedHostBuffer>(bytes);
}

void ConversationCache::release_chunks(std::vector<std::unique_ptr<PinnedHostBuffer>>& chunks) {
    for (auto& c : chunks) pool_.push_back(std::move(c));
    chunks.clear();
}

void ConversationCache::give_back(SessionStore& store, std::unique_ptr<PinnedHostBuffer> buffer) {
    buffer = store.recycle(std::move(buffer));
    if (buffer) spare_.push_back(std::move(buffer));
}

void ConversationCache::trim_pool() {
    while (!spare_.empty() && held_bytes() > budget_) spare_.pop_back();
    while (!pool_.empty() && held_bytes() > budget_) {
        pool_.pop_back();
        chunk_bytes_allocated_ -= kChunkBytes;
    }
}

bool ConversationCache::evict_lru(SessionStore& store, std::uint64_t protect) {
    auto victim = parked_.end();
    for (auto it = parked_.begin(); it != parked_.end(); ++it) {
        if (it->id == protect) continue;
        if (victim == parked_.end() || it->last_use < victim->last_use) victim = it;
    }
    if (victim == parked_.end()) return false;
    spdlog::info("conversation cache: evicted a parked conversation of {} tokens ({:.0f} MiB)",
                 victim->seq.size(), double(victim->bytes()) / kMiB);
    release_chunks(victim->chunks);
    for (auto& e : victim->entries) give_back(store, std::move(e.buffer));
    parked_.erase(victim);
    return true;
}

ConversationCache::Shortfall ConversationCache::shortfall(const model::ModelRuntime& rt,
                                                         const SessionStore& store) const {
    const std::int32_t tokens = store.newest_position().value_or(0);
    if (tokens < kMinParkTokens) return {};
    const std::size_t nchunks = (rt.kv_prefix_bytes(tokens) + kChunkBytes - 1) / kChunkBytes;
    const std::size_t nsnap   = store.entries().size();
    const std::size_t snap    = rt.snapshot_bytes();
    if (used_bytes() + nchunks * kChunkBytes + nsnap * snap > budget_) return {};
    Shortfall out;
    out.chunks = pool_.size() < nchunks ? nchunks - pool_.size() : 0;
    out.spares = spare_.size() < nsnap ? nsnap - spare_.size() : 0;
    return out;
}

void ConversationCache::reserve(const model::ModelRuntime& rt, const SessionStore& store,
                                const std::function<bool()>& waiting) {
    const std::int32_t tokens = store.newest_position().value_or(0);
    if (tokens < kMinParkTokens) return;
    const std::size_t nchunks = (rt.kv_prefix_bytes(tokens) + kChunkBytes - 1) / kChunkBytes;
    const std::size_t nsnap   = store.entries().size();
    const std::size_t snap    = rt.snapshot_bytes();
    if (used_bytes() + nchunks * kChunkBytes + nsnap * snap > budget_) return;
    try {
        while (pool_.size() < nchunks) {
            if (waiting && waiting()) break;
            pool_.push_back(std::make_unique<PinnedHostBuffer>(kChunkBytes));
            chunk_bytes_allocated_ += kChunkBytes;
        }
        while (spare_.size() < nsnap) {
            if (waiting && waiting()) break;
            spare_.push_back(std::make_unique<PinnedHostBuffer>(snap));
        }
    } catch (const std::exception& error) {
        spdlog::warn("conversation cache: pinned allocation failed: {}", error.what());
    }
    trim_pool();
}

std::optional<std::uint64_t> ConversationCache::park(model::ModelRuntime& rt, SessionStore& store,
                                                     std::vector<std::int32_t>& seq,
                                                     std::size_t prompt_len,
                                                     std::uint64_t protect) {
    const auto t0             = Clock::now();
    const std::int32_t tokens = store.newest_position().value_or(0);
    if (tokens <= 0) return std::nullopt;
    const std::size_t kv_bytes = rt.kv_prefix_bytes(tokens);
    const std::size_t nchunks  = (kv_bytes + kChunkBytes - 1) / kChunkBytes;
    const std::size_t need     = nchunks * kChunkBytes + store.entry_bytes();
    if (need > budget_) {
        spdlog::info("conversation cache: {} tokens ({:.0f} MiB) exceed the budget, not parked",
                     tokens, double(need) / kMiB);
        return std::nullopt;
    }
    while (used_bytes() + need > budget_ && evict_lru(store, protect)) {
    }
    if (used_bytes() + need > budget_) return std::nullopt;

    std::vector<std::unique_ptr<PinnedHostBuffer>> chunks;
    try {
        while (chunks.size() < nchunks) {
            if (!pool_.empty()) {
                chunks.push_back(std::move(pool_.back()));
                pool_.pop_back();
            } else {
                chunks.push_back(std::make_unique<PinnedHostBuffer>(kChunkBytes));
                chunk_bytes_allocated_ += kChunkBytes;
            }
        }
    } catch (const std::exception& error) {
        spdlog::warn("conversation cache: pinned allocation failed: {}", error.what());
        release_chunks(chunks);
        trim_pool();
        return std::nullopt;
    }
    rt.kv_prefix_to_host(tokens, chunk_pointers(chunks), kChunkBytes);

    Parked c;
    c.id         = next_id_++;
    c.seq        = std::move(seq);
    c.prompt_len = prompt_len;
    c.kv_tokens  = tokens;
    c.chunks     = std::move(chunks);
    c.entries    = store.release();
    c.last_use   = ++clock_;
    const std::uint64_t id = c.id;
    const std::size_t bytes = c.bytes();
    parked_.push_back(std::move(c));
    // Refill the emptied store from the spare snapshot buffers (no pinned allocation while
    // the next sequence takes its snapshots).
    while (!spare_.empty()) {
        auto rest = store.recycle(std::move(spare_.back()));
        spare_.pop_back();
        if (rest) {
            spare_.push_back(std::move(rest));
            break;
        }
    }
    trim_pool();
    spdlog::info("conversation cache: parked {} tokens ({:.0f} MiB) in {:.1f} ms; {} parked, "
                 "held {:.3f} GiB of {:.3f} GiB",
                 tokens, double(bytes) / kMiB, ms_since(t0), parked_.size(),
                 double(held_bytes()) / kGiB, double(budget_) / kGiB);
    return id;
}

std::optional<std::int32_t> ConversationCache::prepare(model::ModelRuntime& rt,
                                                       SessionStore& store,
                                                       std::vector<std::int32_t>& seq,
                                                       std::span<const std::int32_t> prompt,
                                                       bool allow_reuse,
                                                       std::size_t last_prompt_len,
                                                       std::size_t* resumed_prompt_len) {
    const std::size_t lcp     = common_prefix(seq, prompt);
    const std::int32_t cur    = allow_reuse ? store.best_position(lcp, prompt.size()) : 0;
    const std::int32_t newest = store.newest_position().value_or(0);
    const bool extends        = allow_reuse && lcp >= last_prompt_len;
    const bool want_park      = !seq.empty() && !extends && newest - cur >= kMinParkTokens;
    const Match pre           = allow_reuse ? best_match(prompt) : Match{};
    if (!want_park && pre.position <= cur) return std::nullopt;

    const auto t0             = Clock::now();
    std::uint64_t resident_id = 0;  // parked now; its KV rows are still on the GPU
    if (want_park) {
        // The conversation the prompt switches to is never evicted to make room.
        const auto id = park(rt, store, seq, last_prompt_len,
                             pre.position > cur ? pre.id : 0);
        if (id) {
            resident_id = *id;
        } else if (pre.position <= cur) {
            return std::nullopt;
        }
    }
    store.clear();
    seq.clear();

    Parked* target         = nullptr;
    std::int32_t position  = 0;
    if (pre.position > cur) {
        target   = find(pre.id);
        position = pre.position;
    } else if (resident_id != 0 && cur > 0) {
        target   = find(resident_id);
        position = cur;
    }
    if (target == nullptr) return 0;

    if (target->id != resident_id) {
        rt.kv_prefix_from_host(position, target->kv_tokens, chunk_pointers(target->chunks),
                               kChunkBytes);
    }
    if (target->id != resident_id && common_prefix(target->seq, prompt) >= target->prompt_len) {
        // The prompt continues the parked conversation: it becomes the current sequence again.
        seq = std::move(target->seq);
        if (resumed_prompt_len) *resumed_prompt_len = target->prompt_len;
        for (auto& b : store.adopt(std::move(target->entries))) spare_.push_back(std::move(b));
        release_chunks(target->chunks);
        parked_.erase(parked_.begin() + (target - parked_.data()));
        trim_pool();
        spdlog::info("conversation cache: resumed a parked conversation at {} tokens in {:.1f} ms; "
                     "{} parked",
                     position, ms_since(t0), parked_.size());
        return std::nullopt;
    }
    for (SessionStore::Entry& e : target->entries) {
        if (e.position != position) continue;
        e.last_use = ++clock_;
        rt.restore_from(e.buffer->data(), e.position, e.history);
        break;
    }
    target->last_use  = ++clock_;
    target->from_file = false;
    spdlog::info("conversation cache: restored {} tokens of a parked conversation in {:.1f} ms",
                 position, ms_since(t0));
    return position;
}

namespace {
// A conversation shorter than this (the startup warmup, a title request) is never persisted, so
// it cannot replace the file of a real conversation.
constexpr std::size_t kMinPersistTokens = 4096;

double persist_deadline_seconds() {
    const char* v = std::getenv("PICKLE_KV_PERSIST_DEADLINE");
    const double s = v ? std::atof(v) : 0.0;
    return s > 0.0 ? s : 15.0;
}
} // namespace

bool ConversationCache::save_file(const std::filesystem::path& path, const std::string& identity,
                                  model::ModelRuntime& rt, SessionStore& store,
                                  std::vector<std::int32_t>& seq, std::size_t last_prompt_len) {
    const auto t0       = Clock::now();
    const auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::duration<double>(persist_deadline_seconds()));
    if (rt.state().ram_mirror_device() != nullptr) {
        // The RAM tier keeps cold KV pages in a host mirror; persisting them is not supported.
        spdlog::info("kv persist: RAM KV tier is on, nothing saved");
        return false;
    }
    if (seq.size() >= kMinPersistTokens && store.newest_position().value_or(0) > 0) {
        park(rt, store, seq, last_prompt_len, 0);
    }
    Parked* c = nullptr;
    for (Parked& p : parked_) {
        if (p.seq.size() < kMinPersistTokens || p.entries.empty()) continue;
        if (c == nullptr || p.last_use > c->last_use) c = &p;
    }
    if (c == nullptr) {
        spdlog::info("kv persist: no conversation of {}+ tokens; the existing file is kept",
                     kMinPersistTokens);
        return false;
    }
    if (c->from_file) {
        spdlog::info("kv persist: the loaded conversation was not used; the file is kept as is");
        return true;
    }
    const std::size_t snap = rt.snapshot_bytes();
    PersistMeta meta;
    meta.identity   = identity;
    meta.seq        = c->seq;
    meta.prompt_len = c->prompt_len;
    meta.kv_tokens  = c->kv_tokens;
    meta.kv_bytes   = rt.kv_prefix_bytes(c->kv_tokens);
    std::vector<const void*> kv, data;
    for (const auto& b : c->chunks) kv.push_back(b->data());
    for (const auto& e : c->entries) {
        if (e.buffer->size() < snap || e.position > c->kv_tokens) continue;
        meta.entries.push_back({e.position, e.rope_delta, e.history.prev1, e.history.prev2, snap});
        data.push_back(e.buffer->data());
    }
    std::string error;
    std::uint64_t checksum = 0;
    if (!write_persist_file(path, meta, kv, kChunkBytes, data, &error, &checksum, deadline)) {
        spdlog::warn("kv persist: save to {} failed after {:.0f} ms: {}", path.string(), ms_since(t0), error);
        return false;
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    spdlog::info("kv persist: saved a conversation of {} tokens ({} snapshots, {:.2f} GiB) to {} in {:.0f} ms; "
                 "checksum {:016x}",
                 meta.seq.size(), meta.entries.size(), double(size) / kGiB, path.string(), ms_since(t0),
                 checksum);
    return true;
}

bool ConversationCache::load_file(const std::filesystem::path& path, const std::string& identity,
                                  model::ModelRuntime& rt) {
    const auto t0 = Clock::now();
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::symlink_status(path, ec))) return false;
    const std::size_t snap = rt.snapshot_bytes();
    Parked c;
    std::size_t nchunks = 0;
    const PersistAllocator alloc = [&](const PersistMeta& m, PersistBuffers& buf, std::string* why) {
        if (rt.state().ram_mirror_device() != nullptr) {
            *why = "RAM KV tier is on";
            return false;
        }
        bool sizes_ok = m.kv_bytes == rt.kv_prefix_bytes(m.kv_tokens) &&
                        m.kv_tokens <= rt.options().max_context &&
                        m.seq.size() <= std::size_t(rt.options().max_context);
        for (const auto& e : m.entries) sizes_ok = sizes_ok && e.bytes == snap;
        if (!sizes_ok) {
            *why = "KV or snapshot layout differs";
            return false;
        }
        nchunks = (m.kv_bytes + kChunkBytes - 1) / kChunkBytes;
        if (nchunks * kChunkBytes + m.entries.size() * snap + used_bytes() > budget_) {
            *why = "exceeds the conversation cache budget";
            return false;
        }
        try {
            for (std::size_t i = 0; i < nchunks; ++i) {
                c.chunks.push_back(take_chunk());
                buf.kv_chunks.push_back(c.chunks.back()->data());
            }
            for (const auto& e : m.entries) {
                SessionStore::Entry entry;
                entry.position      = e.position;
                entry.rope_delta    = e.rope_delta;
                entry.history.prev1 = e.prev1;
                entry.history.prev2 = e.prev2;
                entry.buffer        = take_spare(snap);
                buf.entry_data.push_back(entry.buffer->data());
                c.entries.push_back(std::move(entry));
            }
        } catch (const std::exception& error) {
            *why = std::string("pinned allocation failed: ") + error.what();
            return false;
        }
        buf.chunk_bytes = kChunkBytes;
        return true;
    };
    std::string why;
    std::uint64_t checksum = 0;
    auto meta = read_persist_file(path, identity, alloc, &why, &checksum);
    if (!meta) {
        // Buffers taken from the pools (or pinned for this file) go back to the pools.
        release_chunks(c.chunks);
        for (auto& e : c.entries) {
            if (e.buffer) spare_.push_back(std::move(e.buffer));
        }
        c.entries.clear();
        trim_pool();
        spdlog::info("kv persist: ignoring {} ({}); removed", path.string(), why);
        std::filesystem::remove(path, ec);
        return false;
    }
    if (const char* v = std::getenv("PICKLE_KV_PERSIST_VERIFY"); v && v[0] == '1') {
        // Device round trip: the loaded KV stream and every snapshot go to the GPU and back.
        std::vector<std::unique_ptr<PinnedHostBuffer>> back;
        std::vector<void*> kv, bp;
        for (const auto& b : c.chunks) kv.push_back(b->data());
        for (std::size_t i = 0; i < nchunks; ++i) {
            back.push_back(std::make_unique<PinnedHostBuffer>(kChunkBytes));
            bp.push_back(back.back()->data());
        }
        rt.kv_prefix_from_host(meta->kv_tokens, meta->kv_tokens, kv, kChunkBytes);
        rt.kv_prefix_to_host(meta->kv_tokens, bp, kChunkBytes);
        bool kv_same       = true;
        std::uint64_t left = meta->kv_bytes;
        for (std::size_t i = 0; i < nchunks && kv_same; ++i) {
            const std::size_t n = std::size_t(std::min<std::uint64_t>(kChunkBytes, left));
            kv_same = std::memcmp(kv[i], bp[i], n) == 0;
            left -= n;
        }
        std::size_t snaps_same = 0;
        PinnedHostBuffer tmp(snap);
        for (const auto& e : c.entries) {
            rt.restore_from(e.buffer->data(), e.position, e.history);
            rt.snapshot_to(tmp.data());
            snaps_same += std::memcmp(tmp.data(), e.buffer->data(), snap) == 0;
        }
        rt.reset_sequence();
        spdlog::info("kv persist verify: KV device round trip {} ({} bytes), snapshots identical {}/{}",
                     kv_same ? "identical" : "DIFFERS", meta->kv_bytes, snaps_same, c.entries.size());
    }
    c.id         = next_id_++;
    c.seq        = std::move(meta->seq);
    c.prompt_len = meta->prompt_len;
    c.kv_tokens  = meta->kv_tokens;
    c.last_use   = ++clock_;
    c.from_file  = true;
    const std::size_t tokens = c.seq.size();
    parked_.push_back(std::move(c));
    spdlog::info("kv persist: loaded a conversation of {} tokens from {} in {:.0f} ms; checksum {:016x}",
                 tokens, path.string(), ms_since(t0), checksum);
    return true;
}

} // namespace qwengine::engine
