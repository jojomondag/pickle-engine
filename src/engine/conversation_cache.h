#pragma once

// Multi-conversation prompt cache (single GPU sequence).
//
// The runtime holds one token sequence on the GPU. When a prompt shares only a short prefix with
// it (another conversation, or a one-off side request such as a title request), the current
// conversation is parked in pinned host RAM instead of being thrown away: its token sequence,
// the position-addressed KV/indexer rows below its newest snapshot, and its session snapshots
// (GDN/conv/PLE state, indexer rings, DFlash2 ring, n-gram history; moved out of the
// SessionStore, not copied). A later prompt that shares a longer prefix with a parked
// conversation than with the current sequence brings it back: KV rows below the chosen snapshot
// are copied back to the GPU and the snapshot is restored exactly as SessionStore::restore_best
// does, so only the new suffix is prefilled.
//
// Parking applies when the prompt does not extend the previous prompt (lcp < its length) and
// at least kMinParkTokens of snapshotted state would be dropped. Bounded by a host-RAM budget
// (parked KV chunks and snapshot buffers plus pooled free ones), least recently used
// conversation evicted first. Free KV chunks and snapshot buffers are pooled (snapshot buffers
// refill the SessionStore after a park) so steady-state switching allocates no pinned memory.

#include "core/arena.h"
#include "engine/session.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qwengine::model {
class ModelRuntime;
}

namespace qwengine::engine {

class ConversationCache {
public:
    static constexpr std::size_t kChunkBytes     = std::size_t(32) << 20;
    static constexpr std::int32_t kMinParkTokens = 2048;

    explicit ConversationCache(std::size_t budget_bytes) : budget_(budget_bytes) {}

    // Runs before the SessionStore reuse of a new prompt. `seq`/`store` hold the current
    // sequence, `last_prompt_len` the length of the prompt that started it. Returns
    //  - a position p > 0: a parked conversation's state at p was restored into `rt` (store and
    //    seq are empty; prefill from p),
    //  - 0: the caller resets the sequence (store and seq are empty),
    //  - nullopt: apply the normal SessionStore reuse to `seq`/`store` (which may now hold a
    //    parked conversation that the prompt continues).
    // `resumed_prompt_len` (when given) is set to the parked conversation's prompt length on the
    // nullopt+swap outcome, so the caller knows which prompt started `seq`.
    std::optional<std::int32_t> prepare(model::ModelRuntime& rt, SessionStore& store,
                                        std::vector<std::int32_t>& seq,
                                        std::span<const std::int32_t> prompt, bool allow_reuse,
                                        std::size_t last_prompt_len,
                                        std::size_t* resumed_prompt_len = nullptr);

    // Between requests: grows the pools so that parking the current sequence later is only a
    // device-to-host copy (no pinned allocation on the next request's critical path). Skipped
    // when parking it would need an eviction anyway.
    // `waiting` (optional) is asked before every allocation: pinning costs about 0.1 s per GiB,
    // and a request that has arrived meanwhile must not wait for it. The rest is reserved after
    // a later request.
    void reserve(const model::ModelRuntime& rt, const SessionStore& store,
                 const std::function<bool()>& waiting = {});

    // What reserve() would pin now (KV chunks, spare snapshot buffers of rt.snapshot_bytes()),
    // for a helper thread to pin instead (Engine, PICKLE_PIN_REFILL). {0, 0} when nothing is
    // missing or parking the current sequence would need an eviction anyway.
    struct Shortfall {
        std::size_t chunks = 0;
        std::size_t spares = 0;
    };
    [[nodiscard]] Shortfall shortfall(const model::ModelRuntime& rt, const SessionStore& store) const;

    // Startup: hands the cache pinned KV chunks (kChunkBytes each) and snapshot buffers
    // allocated ahead of time (see Engine start-up, PICKLE_PIN_PREALLOC), so neither reserve()
    // nor park() nor load_file() pins memory on the engine thread for a conversation up to the
    // size they were sized for. Whatever exceeds the budget is freed.
    void add_pool(std::vector<std::unique_ptr<PinnedHostBuffer>> chunks,
                  std::vector<std::unique_ptr<PinnedHostBuffer>> spares);

    // Restart persistence (engine/kv_persist.h). save_file (shutdown): parks the current sequence
    // and writes the most recently used parked conversation to `path`. load_file (startup): reads
    // a file whose identity and sizes match into a parked conversation, so the first prompt that
    // continues it resumes like a warm turn; an unusable file is removed. Both log their timing.
    bool save_file(const std::filesystem::path& path, const std::string& identity,
                   model::ModelRuntime& rt, SessionStore& store, std::vector<std::int32_t>& seq,
                   std::size_t last_prompt_len);
    bool load_file(const std::filesystem::path& path, const std::string& identity,
                   model::ModelRuntime& rt);

    [[nodiscard]] std::size_t budget_bytes() const noexcept { return budget_; }
    // Pinned bytes held: KV chunks and snapshot buffers, parked and pooled (<= budget).
    [[nodiscard]] std::size_t held_bytes() const noexcept;
    [[nodiscard]] std::size_t parked() const noexcept { return parked_.size(); }
    [[nodiscard]] std::size_t pooled_chunks() const noexcept { return pool_.size(); }
    [[nodiscard]] std::size_t spare_buffers() const noexcept { return spare_.size(); }

private:
    struct Parked {
        std::uint64_t id = 0;
        std::vector<std::int32_t> seq;
        std::size_t prompt_len = 0;
        std::int32_t kv_tokens = 0;  // KV rows < kv_tokens (page-rounded) are in `chunks`
        std::vector<std::unique_ptr<PinnedHostBuffer>> chunks;
        std::vector<SessionStore::Entry> entries;
        std::uint64_t last_use = 0;
        bool from_file         = false;  // loaded by load_file and not used since

        [[nodiscard]] std::size_t bytes() const noexcept;
    };
    struct Match {
        std::uint64_t id    = 0;
        std::int32_t position = 0;
    };

    [[nodiscard]] Match best_match(std::span<const std::int32_t> prompt) const;
    std::optional<std::uint64_t> park(model::ModelRuntime& rt, SessionStore& store,
                                      std::vector<std::int32_t>& seq, std::size_t prompt_len,
                                      std::uint64_t protect);
    bool evict_lru(SessionStore& store, std::uint64_t protect);
    std::unique_ptr<PinnedHostBuffer> take_chunk();
    std::unique_ptr<PinnedHostBuffer> take_spare(std::size_t bytes);
    void release_chunks(std::vector<std::unique_ptr<PinnedHostBuffer>>& chunks);
    void give_back(SessionStore& store, std::unique_ptr<PinnedHostBuffer> buffer);
    void trim_pool();
    [[nodiscard]] std::size_t used_bytes() const noexcept;
    [[nodiscard]] Parked* find(std::uint64_t id) noexcept;

    std::size_t budget_;
    std::uint64_t clock_   = 0;
    std::uint64_t next_id_ = 1;
    std::vector<Parked> parked_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> pool_;   // free KV chunks
    std::vector<std::unique_ptr<PinnedHostBuffer>> spare_;  // free snapshot buffers
    std::size_t chunk_bytes_allocated_ = 0;                // in use + pooled
};

} // namespace qwengine::engine
