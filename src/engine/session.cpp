#include "engine/session.h"

#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <exception>

namespace qwengine::engine {

bool verify_state() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("PICKLE_VERIFY_STATE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                           std::size_t lcp, std::size_t prompt_len) {
    if (lcp == 0 || prompt_len == 0) return std::nullopt;
    // A snapshot at position p holds the state of tokens [0..p): the next token is written at
    // p. It is therefore reusable whenever p <= lcp (the prompt's first lcp tokens match the
    // sequence) and p <= prompt_len - 1 (at least one prompt token stays to prefill; the
    // first-token pass needs a prompt to run on).
    const std::size_t limit = std::min(lcp, prompt_len - 1);
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::int32_t p = positions[i];
        if (p <= 0 || static_cast<std::size_t>(p) > limit) continue;
        if (!best || p > positions[*best]) best = i;
    }
    return best;
}

std::int32_t SessionStore::best_position(std::size_t lcp, std::size_t prompt_len) const {
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len);
    return index ? positions[*index] : 0;
}

std::vector<SessionStore::Entry> SessionStore::release() {
    std::vector<Entry> out;
    out.swap(entries_);
    return out;
}

std::vector<std::unique_ptr<PinnedHostBuffer>> SessionStore::adopt(std::vector<Entry> entries) {
    clear();
    for (Entry& e : entries) {
        e.last_use = ++clock_;
        entries_.push_back(std::move(e));
    }
    std::vector<std::unique_ptr<PinnedHostBuffer>> excess;
    while (!free_.empty() && entries_.size() + free_.size() > slots_) {
        excess.push_back(std::move(free_.back()));
        free_.pop_back();
    }
    return excess;
}

std::unique_ptr<PinnedHostBuffer> SessionStore::recycle(std::unique_ptr<PinnedHostBuffer> buffer) {
    if (buffer && entries_.size() + free_.size() < slots_) {
        free_.push_back(std::move(buffer));
        return nullptr;
    }
    return buffer;
}

std::vector<std::unique_ptr<PinnedHostBuffer>>
SessionStore::add_free(std::vector<std::unique_ptr<PinnedHostBuffer>> buffers) {
    std::vector<std::unique_ptr<PinnedHostBuffer>> rest;
    for (auto& b : buffers) {
        if (b) b = recycle(std::move(b));
        if (b) rest.push_back(std::move(b));
    }
    return rest;
}

std::size_t SessionStore::entry_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const Entry& e : entries_) bytes += e.buffer->size();
    return bytes;
}

std::int32_t SessionStore::restore_best(model::ModelRuntime& rt, std::size_t lcp,
                                        std::size_t prompt_len) {
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len);
    if (!index) return 0;
    return restore_entry(rt, entries_[*index]);
}

std::int32_t SessionStore::restore_at(model::ModelRuntime& rt, std::int32_t position) {
    for (Entry& entry : entries_) {
        if (entry.position == position) return restore_entry(rt, entry);
    }
    return 0;
}

std::int32_t SessionStore::restore_entry(model::ModelRuntime& rt, Entry& entry) {
    entry.last_use = ++clock_;
    // The usual case in a conversation: the prompt continues exactly where the last answer
    // ended, the device still holds that state, and the copy back from host is skipped.
    bool device_current =
        entry.state_version == rt.state_version() && entry.position == rt.position();
    if (device_current && verify_state()) {
        if (rt.snapshot_equals(entry.buffer->data())) {
            spdlog::info("state check: device equals the snapshot at {} (copy back skipped)",
                         entry.position);
        } else {
            spdlog::error("state check FAILED: device differs from the snapshot at {}",
                          entry.position);
            device_current = false;
        }
    }
    rt.restore_from(entry.buffer->data(), entry.position, entry.history, device_current);
    entry.state_version = rt.state_version();
    rt.set_rope_delta(entry.rope_delta);
    return entry.position;
}

std::size_t SessionStore::eviction_victim() const {
    std::vector<std::size_t> boundaries;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].position % kSnapshotInterval == 0) boundaries.push_back(i);
    }
    std::sort(boundaries.begin(), boundaries.end(), [this](std::size_t a, std::size_t b) {
        return entries_[a].position < entries_[b].position;
    });
    boundaries.resize(std::min<std::size_t>(boundaries.size(), slots_ / 2));
    std::size_t victim = entries_.size();
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (std::find(boundaries.begin(), boundaries.end(), i) != boundaries.end()) continue;
        if (victim == entries_.size() || entries_[i].last_use < entries_[victim].last_use) {
            victim = i;
        }
    }
    if (victim != entries_.size()) return victim;
    return static_cast<std::size_t>(
        std::min_element(entries_.begin(), entries_.end(),
                         [](const Entry& a, const Entry& b) { return a.last_use < b.last_use; }) -
        entries_.begin());
}

bool SessionStore::take(model::ModelRuntime& rt) {
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target != nullptr && target->state_version == rt.state_version()) {
        // Same position and nothing ran since: the buffer already holds this state (a
        // generation that ended on its first token).
        bool same = true;
        if (verify_state()) {
            same = rt.snapshot_equals(target->buffer->data());
            if (same) {
                spdlog::info("state check: snapshot at {} is already current (copy skipped)",
                             position);
            } else {
                spdlog::error("state check FAILED: snapshot at {} is stale", position);
            }
        }
        if (same) {
            target->last_use = ++clock_;
            return true;
        }
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &entries_[eviction_victim()];
        }
    }
    rt.snapshot_to(target->buffer->data());
    target->position      = position;
    target->rope_delta    = rt.rope_delta();
    target->history       = rt.ngram_history();
    target->last_use      = ++clock_;
    target->state_version = rt.state_version();
    return true;
}

void SessionStore::drop_above(std::int32_t position) {
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->position > position) {
            free_.push_back(std::move(it->buffer));
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

std::optional<std::int32_t> SessionStore::newest_position() const noexcept {
    std::optional<std::int32_t> best;
    for (const Entry& e : entries_) {
        if (!best || e.position > *best) best = e.position;
    }
    return best;
}

std::size_t SessionStore::pinned_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const Entry& e : entries_) bytes += e.buffer->size();
    for (const auto& b : free_) bytes += b->size();
    return bytes;
}

} // namespace qwengine::engine
