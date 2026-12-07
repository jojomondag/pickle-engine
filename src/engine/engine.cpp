// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "core/device.h"
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/conversation_cache.h"
#include "engine/kv_persist.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

namespace {
class PinnedRefiller;
}

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::shared_ptr<RequestState> current;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    void run(std::promise<void>* ready);
    void start_runtime();
    void process(RequestState& request);
    void publish_stats();
    [[nodiscard]] std::string kv_identity() const;
    std::string kv_identity_;  // computed once at load, so files replaced later do not relabel KV

    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    std::unique_ptr<engine::ConversationCache> conversations_;  // null when disabled
    std::unique_ptr<PinnedRefiller> refill_;  // null when PICKLE_PIN_REFILL=0 or no cache
    void top_up_pinned();
    text::PromptLookup lookup_;
    std::uint64_t key_switch_rounds_ = 0;  // PICKLE_LOOKUP_KEY=2 switches (diagnostic)
    std::uint64_t splice_rounds_ = 0;  // PICKLE_SPLICE_SAMPLED rounds that spliced a lookup tail
    std::vector<std::int32_t> seq_;
    std::size_t last_prompt_len_ = 0;  // prompt that started seq_
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, options.max_context});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

namespace {

// ---- KV persistence across restarts (engine/kv_persist.h); PICKLE_KV_PERSIST=1 turns it on.
// Bump when the KV planes or the session snapshot change meaning without changing size.
constexpr int kKvLayoutVersion = 1;

std::uint64_t fnv1a(std::string_view s, std::uint64_t h = 0xcbf29ce484222325ull) {
    for (const unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
    return h;
}

std::uint64_t file_hash(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return 0;
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return fnv1a(data);
}

// Large weight shard: size, mtime and a hash of its first and last MiB (cheap; rewriting a shard
// in place with the same size changes the mtime, and a different checkpoint differs in the bytes).
std::string shard_identity(const std::filesystem::path& p) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(p, ec);
    const auto mtime = std::filesystem::last_write_time(p, ec).time_since_epoch().count();
    std::ifstream in(p, std::ios::binary);
    constexpr std::uintmax_t kEdge = 1u << 20;
    std::string head(std::size_t(std::min<std::uintmax_t>(kEdge, size)), '\0');
    std::string tail(head.size(), '\0');
    in.read(head.data(), std::streamsize(head.size()));
    in.seekg(std::streamoff(size - tail.size()));
    in.read(tail.data(), std::streamsize(tail.size()));
    return std::to_string(size) + "@" + std::to_string(mtime) + "#" + std::to_string(fnv1a(tail, fnv1a(head)));
}

// Weight shards, config and tokenizer files of a checkpoint directory, including the tokenizer
// subdirectories (tokenizer-compat/, tokenizer/) the text frontend reads.
void dir_parts(const std::filesystem::path& dir, const std::string& prefix, std::vector<std::string>& parts) {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (e.is_directory(ec) && prefix.empty() && name.starts_with("tokenizer")) {
            dir_parts(e.path(), name + "/", parts);
            continue;
        }
        if (!e.is_regular_file(ec)) continue;
        if (name.ends_with(".safetensors")) {
            parts.push_back(prefix + name + ":" + shard_identity(e.path()));
        } else if (name.ends_with(".json") || name.starts_with("tokenizer") || name == "tiktoken.model" ||
                   name.ends_with(".jinja")) {
            parts.push_back(prefix + name + "#" + std::to_string(file_hash(e.path())));
        }
    }
}

std::string dir_identity(const std::filesystem::path& dir) {
    if (dir.empty()) return "none";
    std::vector<std::string> parts;
    dir_parts(dir, "", parts);
    std::sort(parts.begin(), parts.end());
    std::string all;
    for (const auto& x : parts) all += x + ";";
    return std::to_string(fnv1a(all));
}

bool pin_prealloc_enabled() {
    const char* v = std::getenv("PICKLE_PIN_PREALLOC");
    return v == nullptr || v[0] != '0';
}

// Pinned buffers allocated on a helper thread at start-up (see start_runtime).
struct PinnedPrealloc {
    struct Plan {
        std::size_t snap_bytes = 0;
        std::size_t store      = 0;  // SessionStore snapshot buffers
        std::size_t spare      = 0;  // ConversationCache spare snapshot buffers
        std::size_t chunks     = 0;  // ConversationCache KV chunks (kChunkBytes)
    };
    std::vector<std::unique_ptr<PinnedHostBuffer>> store, spare, chunks;
    std::size_t bytes = 0;
    double ms         = 0.0;
    std::string error;

    // Builds the buffers on `threads` threads (mmap + page faults in parallel, registration
    // serialised in the driver). Order of the result vectors is irrelevant.
    static PinnedPrealloc run(const Plan& plan, int device, unsigned threads) {
        PinnedPrealloc out;
        const auto t0 = std::chrono::steady_clock::now();
        struct Job {
            std::vector<std::unique_ptr<PinnedHostBuffer>>* into;
            std::size_t bytes;
        };
        std::vector<Job> jobs;
        // Engine-critical first: SessionStore buffers, then KV chunks, then spare snapshots.
        for (std::size_t i = 0; i < plan.store && plan.snap_bytes > 0; ++i) jobs.push_back({&out.store, plan.snap_bytes});
        for (std::size_t i = 0; i < plan.chunks; ++i)
            jobs.push_back({&out.chunks, engine::ConversationCache::kChunkBytes});
        for (std::size_t i = 0; i < plan.spare && plan.snap_bytes > 0; ++i) jobs.push_back({&out.spare, plan.snap_bytes});
        std::atomic<std::size_t> next{0};
        std::atomic<bool> stop{false};
        std::mutex mu;
        const auto worker = [&] {
            if (cudaSetDevice(device) != cudaSuccess) {
                std::lock_guard lock(mu);
                if (out.error.empty()) out.error = "cudaSetDevice failed";
                stop = true;
                return;
            }
            for (std::size_t j = next++; j < jobs.size() && !stop; j = next++) {
                try {
                    auto buffer = std::make_unique<PinnedHostBuffer>(PinnedHostBuffer::Registered{},
                                                                     jobs[j].bytes);
                    std::lock_guard lock(mu);
                    jobs[j].into->push_back(std::move(buffer));
                    out.bytes += jobs[j].bytes;
                } catch (const std::exception& error) {
                    std::lock_guard lock(mu);
                    if (out.error.empty()) out.error = error.what();  // the rest is pinned lazily
                    stop = true;
                }
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < std::max(1u, threads); ++t) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                     .count();
        return out;
    }
};

// Tops up the conversation cache's pools and the SessionStore's free snapshot buffers on a
// helper thread (PICKLE_PIN_REFILL, default on), so pinning never runs on the engine thread
// between requests (ConversationCache::reserve did, and every allocation in progress when the
// next request arrived delayed it). Buffers are built with PinnedHostBuffer(Registered): the
// pages are faulted in outside the driver and only the registration runs in it.
class PinnedRefiller {
public:
    explicit PinnedRefiller(int device) : device_(device), thread_([this] { loop(); }) {}
    ~PinnedRefiller() {
        {
            std::lock_guard lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    // Asks for `chunks` more KV chunks and `snaps` more snapshot buffers of `snap_bytes` than
    // the engine holds now (what it has not harvested yet counts as held).
    void want(std::size_t chunks, std::size_t snaps, std::size_t snap_bytes) {
        {
            std::lock_guard lock(mu_);
            const std::size_t have_c = ready_chunks_.size() + (busy_ == Kind::Chunk ? 1 : 0);
            const std::size_t have_s = ready_snaps_.size() + (busy_ == Kind::Snap ? 1 : 0);
            want_chunks_ = chunks > have_c ? chunks - have_c : 0;
            want_snaps_  = snaps > have_s ? snaps - have_s : 0;
            snap_bytes_  = snap_bytes;
        }
        cv_.notify_all();
    }
    void harvest(std::vector<std::unique_ptr<PinnedHostBuffer>>& chunks,
                 std::vector<std::unique_ptr<PinnedHostBuffer>>& snaps) {
        std::lock_guard lock(mu_);
        for (auto& b : ready_chunks_) chunks.push_back(std::move(b));
        for (auto& b : ready_snaps_) snaps.push_back(std::move(b));
        ready_chunks_.clear();
        ready_snaps_.clear();
    }
    [[nodiscard]] std::size_t built() const noexcept { return built_.load(); }

private:
    enum class Kind { None, Chunk, Snap };
    void loop() {
        const bool device_ok = cudaSetDevice(device_) == cudaSuccess;
        std::unique_lock lock(mu_);
        for (;;) {
            cv_.wait(lock, [this] { return stop_ || want_chunks_ > 0 || want_snaps_ > 0; });
            if (stop_ || !device_ok) return;
            // Snapshot buffers first: the SessionStore needs one for every new snapshot.
            const Kind kind        = want_snaps_ > 0 ? Kind::Snap : Kind::Chunk;
            const std::size_t size = kind == Kind::Snap ? snap_bytes_
                                                        : engine::ConversationCache::kChunkBytes;
            if (kind == Kind::Snap) --want_snaps_; else --want_chunks_;
            busy_ = kind;
            lock.unlock();
            std::unique_ptr<PinnedHostBuffer> buffer;
            try {
                buffer = std::make_unique<PinnedHostBuffer>(PinnedHostBuffer::Registered{}, size);
            } catch (const std::exception& error) {
                spdlog::warn("pinned refill: allocation failed: {}", error.what());
            }
            lock.lock();
            busy_ = Kind::None;
            if (!buffer) {
                want_chunks_ = want_snaps_ = 0;  // the engine falls back to lazy pinning
                continue;
            }
            ++built_;
            (kind == Kind::Snap ? ready_snaps_ : ready_chunks_).push_back(std::move(buffer));
        }
    }

    int device_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    Kind busy_ = Kind::None;
    std::size_t want_chunks_ = 0, want_snaps_ = 0, snap_bytes_ = 0;
    std::vector<std::unique_ptr<PinnedHostBuffer>> ready_chunks_, ready_snaps_;
    std::atomic<std::size_t> built_{0};
    std::thread thread_;
};

bool pin_refill_enabled() {
    const char* v = std::getenv("PICKLE_PIN_REFILL");
    return v == nullptr || v[0] != '0';
}

const char* kv_persist_env() {
    const char* v = std::getenv("PICKLE_KV_PERSIST");
    return v != nullptr && v[0] != '\0' && v[0] != '0' ? v : nullptr;
}

std::filesystem::path kv_persist_path() {
    if (const char* p = std::getenv("PICKLE_KV_PERSIST_PATH"); p && *p) return p;
    // No shared fallback: without a per-user home there is no private place, so nothing persists.
    const char* home = std::getenv("HOME");
    if (home == nullptr || home[0] != '/') return {};
    return std::filesystem::path(home) / ".cache" / "pickle-engine" / "kv-persist.bin";
}
} // namespace

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                 options.speculative.backend == SpeculativeBackend::Mtp);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16   = options.dense_bf16;
    ro.mtp          = mtp;
    ro.read_threads = options.read_threads;

    rt_     = std::make_unique<model::ModelRuntime>(ro);
    // Pinned pools allocated ahead of time on a helper thread while the graphs warm up: the
    // SessionStore's snapshot buffers (one per slot) and the conversation cache's KV chunks and
    // spare snapshot buffers for a conversation of the full context. Without it they are pinned
    // lazily on the engine thread (~17 ms per snapshot buffer), which costs the first ~10 turns
    // of every conversation 10-40 ms each.
    std::future<PinnedPrealloc> prealloc;
    if (pin_prealloc_enabled()) {
        PinnedPrealloc::Plan plan;
        plan.snap_bytes = rt_->snapshot_bytes();
        plan.store      = options.snapshots;
        if (options.conversation_cache_gib > 0.0) {
            const auto budget = static_cast<std::size_t>(options.conversation_cache_gib *
                                                         double(1ull << 30));
            plan.spare        = options.snapshots;
            const std::size_t chunk = engine::ConversationCache::kChunkBytes;
            std::size_t chunks =
                rt_->state().ram_mirror_device() != nullptr
                    ? 0
                    : (rt_->kv_prefix_bytes(ro.max_context) + chunk - 1) / chunk;
            const std::size_t spare_bytes = plan.spare * plan.snap_bytes;
            if (spare_bytes > budget) {
                plan.spare = 0;
                chunks     = std::min(chunks, budget / chunk);
            } else {
                chunks = std::min(chunks, (budget - spare_bytes) / chunk);
            }
            plan.chunks = chunks;
        }
        const int device = options.device;
        unsigned threads = 8;
        if (const char* e = std::getenv("PICKLE_PIN_PREALLOC_THREADS"); e != nullptr && *e) {
            threads = static_cast<unsigned>(std::max(1L, std::strtol(e, nullptr, 10)));
        }
        prealloc = std::async(std::launch::async, [plan, device, threads] {
            return PinnedPrealloc::run(plan, device, threads);
        });
    }
    runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                  /*logit_diagnostics=*/false, dflash);
    runner_->warmup_graphs();
    const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                  : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    controller_ = std::make_unique<engine::SpeculationController>(
        to_mode(options.speculative.backend), max_mtp, max_look);
    sessions_ = std::make_unique<engine::SessionStore>(options.snapshots);
    if (options.conversation_cache_gib > 0.0) {
        conversations_ = std::make_unique<engine::ConversationCache>(
            static_cast<std::size_t>(options.conversation_cache_gib * double(1ull << 30)));
    }
    if (prealloc.valid()) {
        const auto t_wait = Clock::now();
        PinnedPrealloc pinned = prealloc.get();
        const double wait_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_wait).count();
        const std::size_t store_n = pinned.store.size();
        const std::size_t spare_n = pinned.spare.size();
        const std::size_t chunk_n = pinned.chunks.size();
        for (auto& b : sessions_->add_free(std::move(pinned.store))) pinned.spare.push_back(std::move(b));
        if (conversations_) {
            conversations_->add_pool(std::move(pinned.chunks), std::move(pinned.spare));
        }
        spdlog::info("pinned prealloc: {} snapshot + {} spare buffers of {:.1f} MiB, {} KV chunks, "
                     "{:.2f} GiB in {:.0f} ms (start waited {:.0f} ms){}{}",
                     store_n, spare_n, double(rt_->snapshot_bytes()) / double(1 << 20), chunk_n,
                     double(pinned.bytes) / double(1ull << 30), pinned.ms, wait_ms,
                     pinned.error.empty() ? "" : "; stopped early: ", pinned.error);
    }
    if (conversations_ && pin_refill_enabled()) refill_ = std::make_unique<PinnedRefiller>(options.device);
    if (kv_persist_env() == nullptr) {
        // Switch off: a conversation left from an earlier run must not linger on disk.
        std::error_code ec;
        if (const auto path = kv_persist_path(); !path.empty()) {
            if (std::filesystem::remove(path, ec)) spdlog::info("kv persist: off, removed {}", path.string());
            engine::remove_stale_temp(path);
        }
    }
    if (kv_persist_env() != nullptr && conversations_ && kv_persist_path().empty()) {
        spdlog::warn("kv persist: no private per-user directory (HOME unset), persistence disabled");
    } else if (kv_persist_env() != nullptr && conversations_) {
        try {
            const auto t_id = std::chrono::steady_clock::now();
            kv_identity_    = kv_identity();
            spdlog::info("kv persist: identity in {:.0f} ms", std::chrono::duration<double, std::milli>(
                                                                  std::chrono::steady_clock::now() - t_id)
                                                                  .count());
            if (const int n = engine::remove_stale_temp(kv_persist_path()); n > 0) {
                spdlog::info("kv persist: removed {} temp file(s) of an interrupted save", n);
            }
            conversations_->load_file(kv_persist_path(), kv_identity_, *rt_);
        } catch (const std::exception& error) {
            spdlog::warn("kv persist: load failed: {}", error.what());
        }
    }

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = options.snapshots;
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        refill_.reset();
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    for (;;) {
        std::shared_ptr<RequestState> request;
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) break;
            request = std::move(queue.front());
            queue.pop_front();
            active  = true;
            current = request;
        }
        if (refill_) top_up_pinned();
        try {
            process(*request);
        } catch (...) {
            request->fail(std::current_exception());
        }
        if (refill_) {
            try {
                top_up_pinned();
            } catch (const std::exception& error) {
                spdlog::warn("pinned refill failed: {}", error.what());
            }
        } else if (conversations_) {
            try {
                conversations_->reserve(*rt_, *sessions_, [this] {
                    std::lock_guard lock(mu);
                    return stopping || !queue.empty();
                });
            } catch (const std::exception& error) {
                spdlog::warn("conversation cache reserve failed: {}", error.what());
            }
        }
        publish_stats();
        std::lock_guard lock(mu);
        active = false;
        current.reset();
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    if (kv_persist_env() != nullptr && conversations_ && rt_ && !kv_identity_.empty()) {
        try {
            conversations_->save_file(kv_persist_path(), kv_identity_, *rt_, *sessions_, seq_,
                                      last_prompt_len_);
        } catch (const std::exception& error) {
            spdlog::warn("kv persist: save failed: {}", error.what());
        }
    }
    refill_.reset();
    runner_.reset();
    rt_.reset();
}

void Engine::Impl::top_up_pinned() {
    std::vector<std::unique_ptr<PinnedHostBuffer>> chunks, snaps;
    refill_->harvest(chunks, snaps);
    if (!snaps.empty()) snaps = sessions_->add_free(std::move(snaps));
    if (!chunks.empty() || !snaps.empty()) {
        conversations_->add_pool(std::move(chunks), std::move(snaps));
    }
    const auto need       = conversations_->shortfall(*rt_, *sessions_);
    const std::size_t own = std::size_t(sessions_->occupied()) + sessions_->free_buffers();
    const std::size_t store_need = own < sessions_->slots() ? sessions_->slots() - own : 0;
    refill_->want(need.chunks, need.spares + store_need, rt_->snapshot_bytes());
}

std::string Engine::Impl::kv_identity() const {
    const auto& ro = rt_->options();
    std::string id = "layout" + std::to_string(kKvLayoutVersion) + " kv" +
                     std::to_string(static_cast<int>(ro.kv)) + " dense" + (ro.dense_bf16 ? "bf16" : "fp8") +
                     " mtp" + (ro.mtp ? "1" : "0") + " ctx" + std::to_string(ro.max_context) + " snap" + std::to_string(rt_->snapshot_bytes()) +
                     " kvb" + std::to_string(rt_->kv_prefix_bytes(64)) + "/" +
                     std::to_string(rt_->kv_prefix_bytes(65536)) + " model" + dir_identity(ro.model_dir) +
                     " dflash" + dir_identity(ro.dflash_dir);
    if (const char* strict = std::getenv("PICKLE_KV_PERSIST_STRICT"); strict && strict[0] == '1') {
        std::error_code ec;
        const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        id += " exe" + std::to_string(std::filesystem::file_size(exe, ec)) + "@" +
              std::to_string(std::filesystem::last_write_time(exe, ec).time_since_epoch().count());
    }
    return id;
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    memory.snapshot_occupied    = sessions_->occupied();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + sessions_->pinned_bytes() +
                               (conversations_ ? conversations_->held_bytes() : 0);
}

void Engine::Impl::process(RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    runner_->set_sampling(sampling);
    // PICKLE_LOCAL_DRAFT_RNG=1: the DFlash draft draws are keyed by (seed, position, pass number);
    // by default the pass number counts every pass since the server started, so the same request
    // samples different drafts (and so different text) depending on what the server did before.
    // With the switch the count restarts with every request (sup-fast-path).
    static const bool kLocalDraftRng = [] {
        const char* v = std::getenv("PICKLE_LOCAL_DRAFT_RNG");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (kLocalDraftRng) rt_->reset_seq();

    // PICKLE_TURN_PROF=1: one log line per request with the wall time of every phase before the
    // first token (queue, reuse/restore, prefill, first-token pass, prompt-end snapshot).
    static const bool turn_prof = [] {
        const char* e = std::getenv("PICKLE_TURN_PROF");
        return e != nullptr && e[0] == '1';
    }();
    const auto ms_of = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    Clock::time_point tp_reuse{}, tp_prefill{}, tp_snap{};
    // The same switch also prints one "turnprof engine" line per request (after the end snapshot)
    // with the host-side stage times (sup-turn-fixed-cost).
    const auto t_lookup0 = Clock::now();
    // Session reuse.
    std::int32_t reused = 0;
    try {
        const bool allow_reuse =
            rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse;
        std::optional<std::int32_t> restored;
        if (conversations_) {
            restored = conversations_->prepare(*rt_, *sessions_, seq_, prompt, allow_reuse,
                                               last_prompt_len_);
        }
        if (restored) {
            reused = *restored;
        } else if (allow_reuse) {
            const std::size_t lcp = engine::common_prefix(seq_, prompt);
            reused                = sessions_->restore_best(*rt_, lcp, prompt.size());
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        seq_.clear();
        sessions_->clear();
        throw;
    }
    const auto t_lookup1 = Clock::now();
    if (turn_prof) tp_reuse = t_lookup1;
    seq_.assign(prompt.begin(), prompt.end());
    last_prompt_len_            = prompt.size();
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    double t_snap_ms = 0.0;
    Clock::time_point t_dec_end{};
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        // Cut chunks only at snapshot boundaries (PICKLE_PREFILL_CUT=<n> overrides, e.g. 4096 =
        // the old cut grid, for A/B runs).
        static const std::int32_t prefill_cut = [] {
            const char* e = std::getenv("PICKLE_PREFILL_CUT");
            return (e != nullptr && e[0] != '\0') ? std::int32_t(std::atoi(e))
                                                   : engine::kSnapshotInterval;
        }();
        hooks.chunk_boundary = prefill_cut;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position % engine::kSnapshotInterval == 0) {
                sessions_->take(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        try {
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(reused)),
                         &hooks);
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        if (turn_prof) tp_prefill = Clock::now();
        // Prompt-end snapshot (a copy of about 75 MB to host). With MTP the first-token pass
        // appends to the MTP layer's state, so the snapshot has to come first. Otherwise that
        // pass only reads the sequence state, and the snapshot waits until the first token is
        // on its way to the client.
        const bool snapshot_before_first_token = rt_->options().mtp;
        const auto t_prefill_end = Clock::now();
        if (snapshot_before_first_token) sessions_->take(*rt_);
        std::vector<unsigned char> state_before;  // PICKLE_VERIFY_STATE only
        if (!snapshot_before_first_token && engine::verify_state()) {
            state_before.resize(rt_->snapshot_bytes());
            rt_->snapshot_to(state_before.data());
        }

        model::StepResult step         = runner_->first_token(n);
        if (const char* dump = std::getenv("PICKLE_LOGIT_DUMP"); dump && *dump) {
            // Diagnostics: the FP32 logits the first generated token was chosen from.
            std::vector<float> row(dims::kVocab);
            CUDA_CHECK(cudaMemcpy(row.data(), rt_->ws().logits, row.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            std::ofstream(std::string(dump) + "." + std::to_string(local_.requests), std::ios::binary)
                .write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
        }
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        // PICKLE_GREEDY_PROBE=1 (diagnostic, sup-greedy-width): one line per generated position
        // with the width of the pass that produced it, the chosen token and the full-head top-2.
        const auto probe_log = [&](const model::StepResult& sr, std::int32_t first_pos, int width) {
            for (int j = 0; j < sr.count; ++j) {
                std::uint32_t b1 = 0;
                std::memcpy(&b1, &sr.probe_v[j][0], sizeof(b1));
                spdlog::info("gprobe p={} T={} j={} c={} a={} {:.5f} b={} {:.5f} x={:08x} m={:08x} "
                             "in={} rc={} rg={} pt={:.4f} bd={:.4f} er={:.4f} f={}",
                             first_pos + j, width, j, sr.licensed[j], sr.probe_id[j][0],
                             sr.probe_v[j][0], sr.probe_id[j][1], sr.probe_v[j][1], b1,
                             sr.probe_mix[j], sr.probe_inset[j], sr.probe_rank_cta[j],
                             sr.probe_rank_glob[j], sr.probe_proxy_t[j], sr.probe_bound[j],
                             sr.probe_err[j], sr.probe_fire[j]);
            }
        };
        if (model::greedy_probe()) {
            spdlog::info("gprobe begin n={}", n);
            probe_log(step, rt_->position(), 0);
        }
        seq_.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::array<float, model::kStepMaxTokens> mtp_conf{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        std::copy(std::begin(step.mtp_conf), std::end(step.mtp_conf), mtp_conf.begin());
        int mtp_available = step.mtp_count;
        if (const char* tv = std::getenv("PICKLE_TRACE_STEPS"); tv != nullptr && std::atoi(tv) > 0) {
            std::string line = fmt::format("steptrace first anchor={} d=", anchor);
            for (int i = 0; i < step.mtp_count && i < model::kStepMaxTokens; ++i) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &step.mtp_conf[i], sizeof(bits));
                line += fmt::format("{}:{:08x},", step.mtp_drafts[i], bits);
            }
            spdlog::info("{}", line);
        }
        decision          = feed(std::span<const TokenId>(&anchor, 1));
        if (!snapshot_before_first_token) {
            if (!state_before.empty()) {
                if (rt_->snapshot_equals(state_before.data())) {
                    spdlog::info("state check: the first-token pass left the state unchanged");
                } else {
                    spdlog::error("state check FAILED: the first-token pass changed the state");
                }
            }
            sessions_->take(*rt_);
        }
        t_snap_ms = ms_between(t_prefill_end, Clock::now()) - ms_between(t_prefill_end, t_first);
        if (turn_prof) {
            tp_snap = Clock::now();
            spdlog::info("turnprof n={} reused={} delta={} prep={:.2f}ms queue={:.2f}ms "
                         "reuse={:.2f}ms prefill={:.2f}ms first={:.2f}ms feed_snap={:.2f}ms "
                         "ttft_engine={:.2f}ms",
                         n, reused, n - reused, rq.preparation.seconds * 1e3,
                         ms_of(rq.submitted, t_begin), ms_of(t_begin, tp_reuse),
                         ms_of(tp_reuse, tp_prefill), ms_of(tp_prefill, t_first),
                         ms_of(t_first, tp_snap), ms_of(t_begin, t_first));
        }
        if (const char* e = std::getenv("PICKLE_PREFILL_TIMING"); e != nullptr && e[0] == '2') {
            spdlog::info("prefillhash n={} logits={:016x} anchor={}", n,
                         runner_->first_logits_hash(), anchor);
        }

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        // Drafts after a stop token are not offered. If the stop token is accepted the
        // generation ends there; tokens verified past it would be thrown away and would leave
        // the state, and the generation-end snapshot, beyond the point where the next prompt
        // continues, so that prompt would prefill the whole answer again. A draft is offered or
        // not by the drafts before it only, never by its own value.
        const std::span<const TokenId> stop_tokens = session.stop_token_ids();
        const auto until_stop = [&](const std::int32_t* drafts, int count) {
            for (int i = 0; i < count; ++i) {
                if (std::find(stop_tokens.begin(), stop_tokens.end(), drafts[i]) !=
                    stop_tokens.end()) {
                    return i + 1;
                }
            }
            return count;
        };
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        // PICKLE_SPEC_STATS=2: per request, the rounds and mean step time of every width and how
        // many drafts each round accepted (measurements for the speculation controller).
        const int spec_stats = [] {
            const char* v = std::getenv("PICKLE_SPEC_STATS");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        std::string spec_trace;  // PICKLE_SPEC_STATS=2: "<drafts><accepted>" per round
        struct WidthStats {
            std::uint64_t rounds = 0;
            double seconds       = 0.0;
            std::array<std::uint64_t, model::kStepMaxTokens + 1> accepted{};
        };
        std::array<WidthStats, model::kStepMaxTokens + 1> width_stats{};
        // PICKLE_ROUND_TRACE=<file>: per request one JSON line per round (source, width, accepted,
        // the drafts verified, the committed tokens, the DFlash block and the lookup proposal that
        // were available), after a line with the context tokens; for offline rejection analysis.
        static std::FILE* round_trace = [] {
            const char* v = std::getenv("PICKLE_ROUND_TRACE");
            return v && *v ? std::fopen(v, "a") : nullptr;
        }();
        const auto trace_ids = [](std::FILE* f, const char* key, const std::int32_t* ids, std::size_t n) {
            std::fprintf(f, "\"%s\":[", key);
            for (std::size_t i = 0; i < n; ++i) std::fprintf(f, i ? ",%d" : "%d", ids[i]);
            std::fprintf(f, "]");
        };
        if (round_trace) {
            std::fprintf(round_trace, "{");
            trace_ids(round_trace, "ctx", seq_.data(), seq_.size());
            std::fprintf(round_trace, ",\"temp\":%.3f}\n", double(rq.sampling.temperature));
        }
        const auto t_decode = Clock::now();
        std::uint64_t fb_steps = 0, fb_rows_total = 0;  // PICKLE_GREEDY_EXACT fallback counters
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                controller_->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                double control_s = 0.0;
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                    control_s += r.seconds;
                }
                if (round_trace) {  // forced control tokens (no drafts): keeps the trace's token path whole
                    std::fprintf(round_trace, "{\"s\":\"C\",\"k\":0,\"a\":0,\"d\":[],");
                    trace_ids(round_trace, "t", control.data(), control.size());
                    std::fprintf(round_trace, ",\"md\":[],\"mc\":[],\"lk\":[],\"lp\":0,\"us\":%.1f}\n", control_s * 1e6);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                // PICKLE_LOOKUP_KEY: several occurrences per key, chosen by agreement with
                // the round's DFlash block (PromptLookup::propose_hint).
                const std::size_t hint_n =
                    rt_->has_dflash() ? std::size_t(std::max(0, mtp_available)) : 0;
                look_n = static_cast<int>(lookup_.propose_hint(
                    seq_, std::span<const TokenId>(mtp_drafts.data(), hint_n),
                    std::span<TokenId>(look.data(), std::size_t(kmax))));
                look_n = until_stop(look.data(), look_n);
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            engine::SpecDecision choice = controller_->decide(
                until_stop(mtp_drafts.data(), std::min(mtp_available, kmax)), look_n, look_p, 0,
                rt_->has_dflash() && mtp_available > 0 ? mtp_conf.data() : nullptr,
                rq.sampling.temperature <= 0.0f);
            // PICKLE_LOOKUP_KEY=2: a DFlash round switches to the lookup proposal when its first
            // two tokens equal the DFlash block's and it is longer than the chosen width (the copy
            // DFlash starts, the lookup continues). Exact: lookup drafts are verified one-hot.
            // PICKLE_LOOKUP_KEY=3: the same, only when the lookup's key matched >= 4 context tokens
            // (keeps 2-token prose keys, common at depth 0 in chat, from switching).
            static const std::size_t kKeyMinMatch = [] {
                const char* v = std::getenv("PICKLE_LOOKUP_KEY_MIN_MATCH");
                return v && *v ? std::size_t(std::atoi(v)) : std::size_t(4);
            }();
            const int key_mode = text::PromptLookup::key_mode();
            if ((key_mode == 2 || (key_mode == 3 && lookup_.match_length() >= kKeyMinMatch)) &&
                choice.source == engine::SpecSource::Mtp &&
                look_n > choice.k && look_n >= 2 && mtp_available >= 2 &&
                look[0] == mtp_drafts[0] && look[1] == mtp_drafts[1]) {
                choice.source = engine::SpecSource::Lookup;
                choice.k      = look_n;
                ++key_switch_rounds_;
            }
            // PICKLE_PROBE_K1_AFTER=<n> (diagnostic): plain width-1 steps once n tokens are generated,
            // so a state built by wide verify passes can be compared with one built at width 1.
            static const long kK1After = [] {
                const char* v = std::getenv("PICKLE_PROBE_K1_AFTER");
                return (v != nullptr && *v) ? std::atol(v) : -1L;
            }();
            if (kK1After >= 0 && long(generated.size()) >= kK1After) {
                choice.source = engine::SpecSource::None;
                choice.k      = 0;
            }
            record_timed();
            static const bool kLookupSplice = [] {
                const char* v = std::getenv("WEZGINE_LOOKUP_SPLICE");
                return v == nullptr || v[0] != '0';
            }();
            // Wezgine's splice thresholds (1f141da): split at the first slot whose confidence is
            // below kSpliceConfSplit, splice a lookup tail when its probability exceeds
            // kSpliceConfJoin. PICKLE_SPLICE_CONF overrides them ("split,join").
            static const std::array<float, 2> kSpliceThresholds = [] {
                std::array<float, 2> t{0.40f, 0.72f};
                const char* v = std::getenv("PICKLE_SPLICE_CONF");
                if (v && *v) {
                    float s = 0.40f, j = 0.72f;
                    if (std::sscanf(v, "%f,%f", &s, &j) == 2) { t = {s, j}; }
                }
                return t;
            }();
            std::array<TokenId, model::kStepMaxTokens> spliced_drafts{};
            std::span<const std::int32_t> drafts;
            int spliced_m = 0;  // PICKLE_SPLICE_SAMPLED: block drafts kept before a lookup tail
            // PICKLE_SPLICE_SAMPLED=1: the splice also under sampling, and its probe matches the
            // whole context (PromptLookup::propose_tail: seq_ ++ the kept block drafts, no
            // re-indexing, the round's own lookup proposal and estimates untouched). Exact under
            // sampling: a spliced round's drafts differ from the block, so StepRunner verifies them
            // all one-hot (draft_kind 0), which is speculative sampling for drafts fixed before
            // the verify's random numbers, whatever chose them.
            static const bool kSpliceSampled = [] {
                const char* v = std::getenv("PICKLE_SPLICE_SAMPLED");
                return v != nullptr && v[0] == '1';
            }();
            if (choice.source == engine::SpecSource::Mtp && kSpliceSampled && kLookupSplice &&
                lookup_enabled && rt_->has_dflash() && kmax >= 2 && choice.k >= 1) {
                int split_m = -1;
                for (int m = 1; m < std::min(choice.k + 1, kmax); ++m) {
                    if (mtp_conf[std::size_t(m)] < kSpliceThresholds[0]) { split_m = m; break; }
                }
                if (split_m > 0) {
                    std::array<TokenId, kMaxLookupDrafts> tail{};
                    float tail_lp = 0.0F;
                    const int tn  = static_cast<int>(lookup_.propose_tail(
                        seq_, std::span<const TokenId>(mtp_drafts.data(), std::size_t(split_m)),
                        std::span<TokenId>(tail.data(), std::size_t(kmax - split_m)), &tail_lp));
                    if (tn > 0 && std::exp(tail_lp) > kSpliceThresholds[1]) {
                        for (int i = 0; i < split_m; ++i)
                            spliced_drafts[std::size_t(i)] = mtp_drafts[std::size_t(i)];
                        for (int i = 0; i < tn; ++i)
                            spliced_drafts[std::size_t(split_m + i)] = tail[std::size_t(i)];
                        const int eff = until_stop(spliced_drafts.data(), split_m + tn);
                        drafts = std::span<const std::int32_t>(spliced_drafts.data(), std::size_t(eff));
                        spliced_m = std::min(split_m, eff);
                        ++splice_rounds_;
                    }
                }
                if (drafts.empty()) {
                    drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
                }
            } else if (choice.source == engine::SpecSource::Mtp) {
                int eff_k = choice.k;
                if (kLookupSplice && lookup_enabled && rt_->has_dflash() &&
                    rq.sampling.temperature <= 0.0f && kmax >= 2 && eff_k >= 1) {
                    // Find first low-confidence DFlash2 slot m >= 1 and probe suffix lookup.
                    int split_m = -1;
                    for (int m = 1; m < std::min(eff_k + 1, kmax); ++m) {
                        if (mtp_conf[std::size_t(m)] < kSpliceThresholds[0]) { split_m = m; break; }
                    }
                    if (split_m > 0) {
                        std::array<TokenId, 24> probe_ctx{};
                        int pn = 0;
                        const int take = static_cast<int>(std::min<std::size_t>(seq_.size(), 15));
                        for (int i = 0; i < take; ++i)
                            probe_ctx[std::size_t(pn++)] = seq_[seq_.size() - std::size_t(take) + std::size_t(i)];
                        probe_ctx[std::size_t(pn++)] = anchor;
                        for (int i = 0; i < split_m; ++i)
                            probe_ctx[std::size_t(pn++)] = mtp_drafts[std::size_t(i)];
                        std::array<TokenId, kMaxLookupDrafts> tail{};
                        const int rem_slots = kmax - split_m;
                        const int tn = static_cast<int>(lookup_.propose(
                            std::span<const TokenId>(probe_ctx.data(), std::size_t(pn)),
                            std::span<TokenId>(tail.data(), std::size_t(rem_slots))));
                        if (tn > 0 && std::exp(lookup_.log_probability()) > kSpliceThresholds[1]) {
                            for (int i = 0; i < split_m; ++i)
                                spliced_drafts[std::size_t(i)] = mtp_drafts[std::size_t(i)];
                            for (int i = 0; i < tn; ++i)
                                spliced_drafts[std::size_t(split_m + i)] = tail[std::size_t(i)];
                            eff_k = until_stop(spliced_drafts.data(), split_m + tn);
                            drafts = std::span<const std::int32_t>(spliced_drafts.data(), std::size_t(eff_k));
                        }
                    }
                }
                if (drafts.empty() && eff_k > 0) {
                    drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(eff_k));
                }
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const std::int32_t probe_p0 = rt_->position();
            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            // With PICKLE_SPLICE_SAMPLED the round's width is what was verified (a splice can
            // verify more drafts than the block width chosen); otherwise the old accounting.
            const int width = kSpliceSampled ? 1 + static_cast<int>(drafts.size()) : 1 + choice.k;
            if (r.fb_rows > 0) { ++fb_steps; fb_rows_total += r.fb_rows; }
            if (model::greedy_probe()) probe_log(r, probe_p0 + 1, int(drafts.size()) + 1);
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (width <= model::kStepMaxTokens) {
                WidthStats& ws = width_stats[std::size_t(width)];
                ++ws.rounds;
                ws.seconds += r.seconds;
                ++ws.accepted[std::size_t(std::clamp(r.accepted, 0, model::kStepMaxTokens))];
            }
            if (spec_stats && width <= model::kStepMaxTokens) {
                if (spec_stats >= 2) {
                    spec_trace += static_cast<char>('0' + choice.k);
                    spec_trace += static_cast<char>('0' + r.accepted);
                    spec_trace += choice.source == engine::SpecSource::Lookup ? 'L' : ' ';
                }
            }
            // PICKLE_TRACE_STEPS=<n> (diagnostic): the first n rounds of every request, with the
            // drafts offered, the licensed tokens and the bit pattern of the next round's draft
            // confidences, so two servers can be compared bit for bit (sup-fast-path).
            static const int kTraceSteps = [] {
                const char* v = std::getenv("PICKLE_TRACE_STEPS");
                return (v != nullptr && *v) ? std::atoi(v) : 0;
            }();
            if (kTraceSteps > 0 && result.speculative.rounds < std::uint64_t(kTraceSteps)) {
                std::string line = fmt::format("steptrace {} k={} acc={} d=", result.speculative.rounds,
                                               choice.k, r.accepted);
                for (const auto t : drafts) line += fmt::format("{},", t);
                line += " l=";
                for (const auto t : r.tokens()) line += fmt::format("{},", t);
                line += " c=";
                for (int i = 0; i < r.mtp_count && i < model::kStepMaxTokens; ++i) {
                    std::uint32_t bits = 0;
                    std::memcpy(&bits, &r.mtp_conf[i], sizeof(bits));
                    line += fmt::format("{:08x},", bits);
                }
                spdlog::info("{}", line);
            }
            if (round_trace) {
                const auto lic = r.tokens();
                std::fprintf(round_trace, "{\"s\":\"%c\",\"k\":%d,\"a\":%d,",
                             drafts.data() == spliced_drafts.data()       ? 'S'
                             : choice.source == engine::SpecSource::Mtp    ? 'M'
                             : choice.source == engine::SpecSource::Lookup ? 'L'
                                                                           : 'N',
                             static_cast<int>(drafts.size()), r.accepted);
                std::fprintf(round_trace, "\"sp\":%d,", spliced_m);
                trace_ids(round_trace, "d", drafts.data(), drafts.size());
                std::fprintf(round_trace, ",");
                trace_ids(round_trace, "t", lic.data(), lic.size());
                std::fprintf(round_trace, ",");
                trace_ids(round_trace, "md", mtp_drafts.data(), std::size_t(std::max(0, mtp_available)));
                std::fprintf(round_trace, ",\"mc\":[");
                for (int i = 0; i < mtp_available && rt_->has_dflash(); ++i)
                    std::fprintf(round_trace, i ? ",%.3f" : "%.3f", double(mtp_conf[std::size_t(i)]));
                std::fprintf(round_trace, "],");
                trace_ids(round_trace, "lk", look.data(), std::size_t(look_n));
                std::fprintf(round_trace, ",\"lp\":%.4f,\"us\":%.1f}\n", double(look_p), r.seconds * 1e6);
            }
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                if (spliced_m > 0) {
                    // Only the kept block positions are block observations.
                    controller_->record_mtp_outcome(spliced_m, std::min(r.accepted, spliced_m));
                } else {
                    controller_->record_mtp_outcome(choice.k, r.accepted);
                }
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens +=
                std::uint64_t(kSpliceSampled ? static_cast<int>(drafts.size()) : choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            std::copy(std::begin(r.mtp_conf), std::end(r.mtp_conf), mtp_conf.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        if (round_trace) {
            std::fprintf(round_trace, "{\"end\":1}\n");
            std::fflush(round_trace);
        }
        if (fb_steps > 0 || std::getenv("PICKLE_GREEDY_EXACT") != nullptr) {
            spdlog::info("greedy exact: {} of {} steps rescored {} screen ranges (~1461 tokens each)",
                         fb_steps, result.speculative.rounds, fb_rows_total);
        }
        if (spec_stats) {
            std::string line;
            for (int w = 1; w <= model::kStepMaxTokens; ++w) {
                const WidthStats& ws = width_stats[std::size_t(w)];
                if (ws.rounds == 0) continue;
                line += " | T=" + std::to_string(w) + " n=" + std::to_string(ws.rounds) + " " +
                        std::to_string(static_cast<int>(ws.seconds / double(ws.rounds) * 1e6)) +
                        "us acc";
                for (int a = 0; a < w; ++a) line += " " + std::to_string(ws.accepted[std::size_t(a)]);
            }
            spdlog::info("spec stats{}", line);
            if (spec_stats >= 2) spdlog::info("spec trace {}", spec_trace);
        }
        if (const char* yd = std::getenv("PICKLE_YIELD_DUMP"); yd && *yd) {
            std::string line;
            for (int s = 0; s < 2; ++s) {
                const auto src = s == 0 ? engine::SpecSource::Mtp : engine::SpecSource::Lookup;
                for (int b = 0; b < engine::SpeculationController::kYieldBuckets; ++b) {
                    for (int w = 1; w <= engine::SpeculationController::kMaxWidth; ++w) {
                        const uint64_t n = controller_->yield_samples(src, b, w);
                        if (n == 0) continue;
                        line += " | " + std::string(src == engine::SpecSource::Mtp ? "mtp" : "lk") +
                                " b" + std::to_string(b) + " w" + std::to_string(w) + " n=" +
                                std::to_string(n) + " y=" +
                                std::to_string(controller_->yield_tokens_per_ms(src, b, w) * 1000.0);
                    }
                }
            }
            spdlog::info("yield dump{}", line);
        }
        if (const char* ws2 = std::getenv("PICKLE_WIDTH_STATS"); ws2 && *ws2) {
            std::string line;
            for (int w = 1; w <= model::kStepMaxTokens; ++w) {
                const WidthStats& ws = width_stats[std::size_t(w)];
                if (ws.rounds == 0) continue;
                line += " | w" + std::to_string(w) + " n=" + std::to_string(ws.rounds) + " " +
                        std::to_string(static_cast<int>(ws.seconds / double(ws.rounds) * 1e6)) + "us";
            }
            spdlog::info("width stats{}", line);
        }
        const auto t_end                       = Clock::now();
        t_dec_end                              = t_end;
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
    } catch (...) {
        seq_.clear();
        sessions_->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    const auto t_fin = Clock::now();
    const double total_ms = ms_between(t_begin, t_fin);
    rq.finish(std::move(result));

    // Generation-end snapshot, after the client has its answer: the next request cannot start
    // before this function returns, so the state is the same as before the hand-over.
    try {
        sessions_->take(*rt_);
    } catch (const std::exception& error) {
        spdlog::warn("generation-end snapshot failed: {}", error.what());
        seq_.clear();
        sessions_->clear();
    }
    if (turn_prof) {
        spdlog::info("turnprof engine n={} reused={} queue={:.2f} pre_lookup={:.2f} lookup={:.2f} "
                     "prefill+first={:.2f} first_snap={:.2f} decode={:.2f} post={:.2f} run_total={:.2f} "
                     "end_snap={:.2f} ms",
                     n, reused, ms_between(rq.submitted, t_begin), ms_between(t_begin, t_lookup0),
                     ms_between(t_lookup0, t_lookup1), ms_between(t_lookup1, t_first), t_snap_ms,
                     ms_between(t_first, t_dec_end), ms_between(t_dec_end, t_fin), total_ms,
                     ms_between(t_fin, Clock::now()));
    }
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_request   = impl_->active;
    stats.prep_cache_hits  = impl_->frontend.incremental_prepare_hits();
    stats.prep_cache_bytes = impl_->frontend.incremental_prepare_cache_bytes();
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
