#pragma once

// Session snapshots for prompt-prefix reuse across requests (single sequence).
//
// The engine tracks the token sequence `seq` whose state the runtime holds: every prompt token
// plus every generated token, including the not-yet-processed pending anchor (the MTP KV of the
// last processed position was built with it). A snapshot taken at position p holds the
// non-position-addressed state after seq[0..p); the position-addressed KV/indexer caches stay
// valid for positions < p while seq[0..p] is unchanged.
//
// Invariant: every stored snapshot matches the current `seq` prefix. Whenever the sequence is
// rewound to position p (restore or reset), snapshots above p are dropped.
//
// Reuse rule for a new prompt with longest common prefix L against `seq`: restore the snapshot
// with the largest position p <= min(L - 1, prompt_len - 1) (strictly below L: token p must be
// unchanged because the MTP KV at p - 1 was built with it; at least one prompt token must be
// prefilled to produce logits).

#include "core/arena.h"
#include "io/ple_store.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qwengine::model {
class ModelRuntime;
}

namespace qwengine::engine {

// Minimum distance between snapshots taken at prefill chunk boundaries.
inline constexpr std::int32_t kSnapshotInterval = 16384;

// PICKLE_VERIFY_STATE=1: every skipped snapshot copy is checked against the device state and
// logged ("state check: ..."); a mismatch falls back to the copy.
[[nodiscard]] bool verify_state() noexcept;

// Longest common prefix of two token sequences.
[[nodiscard]] std::size_t common_prefix(std::span<const std::int32_t> a,
                                        std::span<const std::int32_t> b) noexcept;

// Index of the snapshot to restore (largest position <= min(lcp - 1, prompt_len - 1), position
// > 0), or nullopt.
[[nodiscard]] std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                                         std::size_t lcp, std::size_t prompt_len);

class SessionStore {
public:
    explicit SessionStore(std::uint32_t slots) : slots_(slots) {}

    struct Entry {
        std::int32_t position   = 0;
        std::int32_t rope_delta = 0;
        io::NgramHistory history{};
        std::uint64_t last_use = 0;
        // ModelRuntime::state_version() when the device last equalled this snapshot (taken or
        // restored). While the runtime is still at that version, restoring it needs no copy.
        std::uint64_t state_version = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    // Restores into `rt` the best snapshot for a prompt (see the reuse rule); returns the restored
    // position or 0 when none applies (the caller then resets the sequence).
    std::int32_t restore_best(model::ModelRuntime& rt, std::size_t lcp, std::size_t prompt_len);

    // Restores the snapshot at `position` itself (the splice resume: the generation end, above
    // what the reuse rule allows); returns the restored position or 0 when there is no such entry.
    std::int32_t restore_at(model::ModelRuntime& rt, std::int32_t position);

    // Snapshots the runtime at rt.position() (> 0). Replaces a snapshot at the same position;
    // otherwise uses a free slot (pinned buffer allocated lazily) or evicts one (see
    // eviction_victim). Returns false when no pinned buffer could be allocated.
    bool take(model::ModelRuntime& rt);

    // Drops snapshots with position > `position` (their state is past a divergence point).
    void drop_above(std::int32_t position);
    void clear() { drop_above(0); }

    // Position restore_best would restore (0 when none applies), without restoring it.
    [[nodiscard]] std::int32_t best_position(std::size_t lcp, std::size_t prompt_len) const;

    // Conversation cache hand-over: release() moves every snapshot out (the store is then empty
    // for a new sequence), adopt() takes back snapshots of the sequence that becomes current
    // and returns the buffers that no longer fit the slots, recycle() keeps an unused snapshot
    // buffer while slots allow and otherwise hands it back.
    [[nodiscard]] std::vector<Entry> release();
    [[nodiscard]] std::vector<std::unique_ptr<PinnedHostBuffer>> adopt(std::vector<Entry> entries);
    [[nodiscard]] std::unique_ptr<PinnedHostBuffer> recycle(std::unique_ptr<PinnedHostBuffer> buffer);
    // Startup: hands the store pinned snapshot buffers allocated ahead of time, so take() does
    // not pin one per new slot on a request's critical path. Buffers beyond the free slots are
    // returned.
    [[nodiscard]] std::vector<std::unique_ptr<PinnedHostBuffer>>
    add_free(std::vector<std::unique_ptr<PinnedHostBuffer>> buffers);
    [[nodiscard]] const std::vector<Entry>& entries() const noexcept { return entries_; }
    [[nodiscard]] std::size_t entry_bytes() const noexcept;

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::size_t free_buffers() const noexcept { return free_.size(); }
    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }
    [[nodiscard]] std::optional<std::int32_t> newest_position() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    // Marks the entry used, restores it into `rt` (skipping the copy back when the device still
    // holds that exact state) and returns its position.
    std::int32_t restore_entry(model::ModelRuntime& rt, Entry& entry);

    // The snapshot to overwrite when every slot is in use: the least recently used one, sparing
    // the lowest chunk-boundary snapshots (up to half of the slots). A new conversation, or a
    // compacted one, that keeps the same system prompt and tools resumes from those; the turn
    // snapshots of a long session would otherwise push them all out.
    [[nodiscard]] std::size_t eviction_victim() const;

    std::uint32_t slots_;
    std::uint64_t clock_ = 0;
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_;
};

} // namespace qwengine::engine
