// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/conversation_cache.h"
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
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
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

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

std::string trim_copy(std::string text) {
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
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

    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    std::unique_ptr<engine::ConversationCache> conversations_;  // null when disabled
    text::PromptLookup lookup_;
    std::vector<std::int32_t> seq_;
    std::size_t last_prompt_len_ = 0;  // prompt that started seq_
    // Images of seq_ (token-identical prompts can hold different images).
    struct VisionSpan {
        std::int32_t offset = 0;
        std::int32_t count  = 0;
        std::uint64_t hash  = 0;
    };
    std::vector<VisionSpan> seq_vision_;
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
    ro.dense_bf16    = options.dense_bf16;
    ro.mtp           = mtp;
    ro.enable_vision = options.enable_vision;
    ro.read_threads  = options.read_threads;

    rt_     = std::make_unique<model::ModelRuntime>(ro);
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
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        rt_->vision_vram_bytes();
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
        try {
            process(*request);
        } catch (...) {
            request->fail(std::current_exception());
        }
        if (conversations_) {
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
    runner_.reset();
    rt_.reset();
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

    // Session reuse.
    std::int32_t reused = 0;
    // The splice resume (below): the tokens after the echoed answer, and the sequence built from
    // the conversation's own answer tokens + the new suffix. Empty when the splice did not fire.
    std::size_t splice_boundary  = 0;
    std::vector<std::int32_t> spliced;
    try {
        const bool allow_reuse =
            rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse;
        // A sequence with images is neither parked nor matched against parked ones: the
        // conversation cache compares tokens only, and two different images of one size are
        // the same tokens. Such a request takes the plain SessionStore reuse below.
        const auto& new_imgs      = rq.prompt.images;
        const bool vision_involved = !new_imgs.empty() || !seq_vision_.empty();
        std::optional<std::int32_t> restored;
        std::size_t resumed_prompt_len = 0;
        if (conversations_ && !vision_involved) {
            restored = conversations_->prepare(*rt_, *sessions_, seq_, prompt, allow_reuse,
                                               last_prompt_len_, &resumed_prompt_len);
        }
        if (restored) {
            reused = *restored;
        } else if (allow_reuse) {
            std::size_t lcp = engine::common_prefix(seq_, prompt);
            // Vision: clamp the reuse length at the first image that differs (offset/count/hash)
            // so a new or re-encoded image re-prefills from there.
            const std::size_t min_i = std::min(seq_vision_.size(), new_imgs.size());
            for (std::size_t i = 0; i < min_i; ++i) {
                const auto& a        = seq_vision_[i];
                const auto& b        = new_imgs[i];
                const std::size_t sa = static_cast<std::size_t>(a.offset);
                const std::size_t sb = static_cast<std::size_t>(b.token_offset);
                if (sa >= lcp && sb >= lcp) break;
                if (a.offset != b.token_offset || a.count != b.token_count ||
                    a.hash != b.image.content_hash) {
                    lcp = std::min(lcp, std::min(sa, sb));
                    break;
                }
            }
            if (seq_vision_.size() > min_i) {
                lcp = std::min(lcp, static_cast<std::size_t>(seq_vision_[min_i].offset));
            }
            if (new_imgs.size() > min_i) {
                lcp = std::min(lcp, static_cast<std::size_t>(new_imgs[min_i].token_offset));
            }
            // Splice resume: the client re-tokenised the previous answer differently, so the lcp
            // breaks inside the answer region even though the conversation continues. The state at
            // the generation end already holds the answer: keep it (the engine's own tokens stay
            // canonical) and prefill only the tokens after the echoed answer, instead of
            // re-prefilling the whole answer. Requires the prompt prefix to be intact, a closed
            // assistant message to align with, and the answer text to still match (a
            // re-tokenisation, not an edited answer).
            const std::size_t floor_len =
                resumed_prompt_len ? resumed_prompt_len : last_prompt_len_;
            const auto newest = sessions_->newest_position();
            spdlog::debug("splice check: lcp={} floor={} newest={} answer_end_token={} seq={} "
                          "prompt={}",
                          lcp, floor_len, static_cast<long>(newest.value_or(-1)),
                          rq.prompt.answer_end_token.value_or(static_cast<std::size_t>(-1)),
                          seq_.size(), prompt.size());
            static const int splice_resume = [] {
                const char* v = std::getenv("PICKLE_SPLICE_RESUME");
                return v != nullptr ? std::atoi(v) : 1;
            }();
            if (splice_resume && newest && *newest > 0 && lcp >= floor_len &&
                static_cast<std::size_t>(*newest) >= lcp && rq.prompt.answer_end_token &&
                seq_.size() >= floor_len) {
                const std::size_t boundary = *rq.prompt.answer_end_token;
                if (boundary >= floor_len && boundary < prompt.size()) {
                    const std::vector<std::int32_t> old_answer(
                        seq_.begin() + static_cast<std::ptrdiff_t>(floor_len), seq_.end());
                    const std::vector<std::int32_t> new_answer(
                        prompt.begin() + static_cast<std::ptrdiff_t>(floor_len),
                        prompt.begin() + static_cast<std::ptrdiff_t>(boundary));
                    const std::string old_text = frontend.decode(old_answer, false);
                    const std::string new_text = frontend.decode(new_answer, false);
                    // Both regions start at the assistant header ("<|im_start|>assistant\n<think>");
                    // compare the bodies. Two relations count as "the same answer": the body
                    // re-tokenises to the same text (after trimming - the template trims the
                    // answer), or the client dropped the reasoning (old body = reasoning +
                    // </think> + content, new body = </think> + content; the reasoning simply
                    // stays in the restored KV).
                    const auto body_of = [](const std::string& t) {
                        const std::size_t k = t.find("<think>");
                        return k == std::string::npos ? t : t.substr(k + 7);
                    };
                    const std::string old_body = body_of(old_text);
                    const std::string new_body = body_of(new_text);
                    const auto trimmed = [](std::string s) { return trim_copy(std::move(s)); };
                    // The old region runs to the end of the sequence, so it carries the committed
                    // turn terminator (the "<|im_end|>" the model generated as the stop token);
                    // the new region ends at answer_end_token, before the message's "<|im_end|>".
                    // Strip it from the old side before comparing.
                    constexpr std::string_view kImEnd = "<|im_end|>";
                    const auto strip_im_end = [kImEnd](std::string& s) {
                        while (s.size() >= kImEnd.size() &&
                               s.compare(s.size() - kImEnd.size(), kImEnd.size(), kImEnd) == 0)
                            s.erase(s.size() - kImEnd.size());
                    };
                    std::string old_cmp = trimmed(old_body);
                    std::string new_cmp = trimmed(new_body);
                    strip_im_end(old_cmp);
                    bool same_text      = old_cmp == new_cmp;
                    std::size_t reasoning_len = 0;
                    if (!same_text) {
                        const std::size_t close = old_body.find("</think>");
                        if (close != std::string::npos) {
                            reasoning_len = close;
                            old_cmp       = trimmed(old_body.substr(close));
                            strip_im_end(old_cmp);
                            same_text     = old_cmp == new_cmp;
                        }
                    }
                    const std::int32_t at =
                        same_text ? sessions_->restore_at(*rt_, *newest) : 0;
                    if (at > 0) {
                        reused  = at;
                        splice_boundary = boundary;
                        spliced.assign(seq_.begin(),
                                       seq_.begin() + static_cast<std::ptrdiff_t>(at));
                        spliced.insert(spliced.end(),
                                       prompt.begin() + static_cast<std::ptrdiff_t>(boundary),
                                       prompt.end());
                        spdlog::info("spliced resume: kept {} tokens of the conversation, "
                                     "re-prefilling {} of {}{}",
                                     static_cast<long>(at), prompt.size() - boundary,
                                     prompt.size(),
                                     reasoning_len > 0 ? " (the client dropped the reasoning)"
                                                        : " (the answer re-tokenised differently)");
                    } else if (!same_text) {
                        std::string tail;
                        for (std::size_t k = old_answer.size() > 4 ? old_answer.size() - 4 : 0;
                             k < old_answer.size(); ++k)
                            tail += frontend.decode(std::span<const std::int32_t>(
                                        old_answer.data() + k, 1),
                                        false) + "+";
                        spdlog::debug("old_answer tail tokens: {} ({} tokens)", tail,
                                      old_answer.size());
                        std::size_t d = 0;
                        while (d < std::min(old_cmp.size(), new_cmp.size()) &&
                               old_cmp[d] == new_cmp[d])
                            ++d;
                        const auto ctx = [](const std::string& s, std::size_t k) {
                            const std::size_t lo = k > 20 ? k - 20 : 0;
                            return s.substr(lo, 60);
                        };
                        spdlog::debug("splice resume skipped: the answer text differs at {} "
                                      "(old {} chars, new {} chars)\n  old: [{:.60}]\n  "
                                      "new: [{:.60}]",
                                      d, old_cmp.size(), new_cmp.size(), ctx(old_cmp, d),
                                      ctx(new_cmp, d));
                    }
                }
            }
            if (spliced.empty()) {
                reused = sessions_->restore_best(*rt_, lcp, prompt.size());
            }
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            const std::span<const std::int32_t> seed =
                spliced.empty()
                    ? std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused))
                    : std::span<const std::int32_t>(spliced).subspan(0, std::size_t(reused));
            rt_->reset_dflash_supplement(seed);
            if (spliced.empty()) spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        seq_.clear();
        seq_vision_.clear();
        sessions_->clear();
        throw;
    }
    const bool do_splice = !spliced.empty();
    if (do_splice) {
        seq_ = std::move(spliced);
    } else {
        seq_.assign(prompt.begin(), prompt.end());
    }
    // Client-facing reuse count, in prompt space. Unspliced, `reused` already counts prompt
    // tokens. Spliced, `reused` is a position of the OLD sequence (the generation end, past the
    // answer the client re-sent); the new prompt is covered by the restored state only up to
    // splice_boundary (the prefix plus the canonical answer region), the rest is re-prefilled.
    const std::size_t cached_prompt =
        do_splice ? splice_boundary : static_cast<std::size_t>(reused);
    // The device position runs ahead of the prompt index by this much after a splice (the old
    // sequence's answer region is longer than the re-sent one); progress is reported in prompt
    // space, so it subtracts the offset back out.
    const std::int32_t progress_offset =
        do_splice
            ? static_cast<std::int32_t>(reused) - static_cast<std::int32_t>(splice_boundary)
            : 0;
    const std::size_t prefill_offset =
        do_splice ? splice_boundary : static_cast<std::size_t>(reused);
    last_prompt_len_            = prompt.size();
    seq_vision_.clear();
    seq_vision_.reserve(rq.prompt.images.size());
    for (const auto& img : rq.prompt.images) {
        seq_vision_.push_back(VisionSpan{img.token_offset, img.token_count, img.image.content_hash});
    }
    result.reused_prompt_tokens = static_cast<std::uint32_t>(cached_prompt);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(cached_prompt);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(cached_prompt)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(cached_prompt),
                                    position - progress_offset,
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(static_cast<std::int32_t>(cached_prompt));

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
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position % engine::kSnapshotInterval == 0) {
                sessions_->take(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        try {
            model::EncodedVisionBatch encoded_vision;
            model::VisionPrefillInput vis_prefill;
            const model::VisionPrefillInput* vis_ptr = nullptr;
            if (rq.prompt.has_vision()) {
                std::vector<model::VisionImageInput> vis_inputs;
                vis_inputs.reserve(rq.prompt.images.size());
                for (const auto& pimg : rq.prompt.images) {
                    vis_inputs.push_back(model::VisionImageInput{
                        .grid_h       = pimg.image.grid_h,
                        .grid_w       = pimg.image.grid_w,
                        .patches      = pimg.image.patches_bf16.data(),
                        .token_offset = pimg.token_offset,
                        .token_count  = pimg.token_count,
                    });
                }
                // min_token_pos = prefill_offset: the embeds must cover exactly the tokens the
                // prefill below re-processes (splice-aware; equals `reused` unspliced).
                encoded_vision                  = rt_->encode_vision(vis_inputs, static_cast<int32_t>(prefill_offset));
                vis_prefill.mrope_t             = rq.prompt.mrope_t.data();
                vis_prefill.mrope_h             = rq.prompt.mrope_h.data();
                vis_prefill.mrope_w             = rq.prompt.mrope_w.data();
                vis_prefill.prompt_len          = n;
                vis_prefill.rope_delta          = rq.prompt.mrope_delta;
                vis_prefill.vision_embeds       = encoded_vision.embeds;
                vis_prefill.vision_token_pos    = encoded_vision.token_positions.data();
                vis_prefill.total_vision_tokens =
                    static_cast<std::int32_t>(encoded_vision.token_positions.size());
                vis_ptr = &vis_prefill;
            }
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(prefill_offset),
                         &hooks, std::nullopt, vis_ptr);
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            seq_vision_.erase(
                std::remove_if(seq_vision_.begin(), seq_vision_.end(),
                               [&](const VisionSpan& s) { return s.offset > cancelled.position; }),
                seq_vision_.end());
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - prefill_offset);
        // Prompt-end snapshot (a copy of about 75 MB to host). With MTP the first-token pass
        // appends to the MTP layer's state, so the snapshot has to come first. Otherwise that
        // pass only reads the sequence state, and the snapshot waits until the first token is
        // on its way to the client.
        const bool snapshot_before_first_token = rt_->options().mtp;
        if (snapshot_before_first_token) sessions_->take(*rt_);
        std::vector<unsigned char> state_before;  // PICKLE_VERIFY_STATE only
        if (!snapshot_before_first_token && engine::verify_state()) {
            state_before.resize(rt_->snapshot_bytes());
            rt_->snapshot_to(state_before.data());
        }

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        seq_.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        std::array<float, model::kStepMaxTokens> block_conf{};
        std::copy(std::begin(step.draft_conf), std::end(step.draft_conf), block_conf.begin());
        int mtp_available = step.mtp_count;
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

        // Suffix lookup: on in Auto/Lookup mode; in DFlash mode alongside the block drafts when
        // PICKLE_DFLASH_LOOKUP != 0 (default on, roadmap lever #7) — decide() then lets the two
        // sources compete per round (PromptLookup's probability already weights long matches).
        static const int dflash_lookup = [] {
            const char* v = std::getenv("PICKLE_DFLASH_LOOKUP");
            return v != nullptr ? std::atoi(v) : 1;
        }();
        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup ||
                                    (options.speculative.backend == SpeculativeBackend::DFlash &&
                                     dflash_lookup != 0);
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
        // PICKLE_SPEC_STATS=1: per request, the rounds and mean step time of every width and how
        // many drafts each round accepted (measurements for the speculation controller).
        static const int spec_stats = [] {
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
        const auto t_decode = Clock::now();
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
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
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
                look_n = static_cast<int>(lookup_.propose(
                    seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                look_n = until_stop(look.data(), look_n);
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            const engine::SpecDecision choice = controller_->decide(
                until_stop(mtp_drafts.data(), std::min(mtp_available, kmax)), look_n, look_p,
                /*lookup_window=*/0, mtp_available > 0 ? block_conf.data() : nullptr);
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (spec_stats && width <= model::kStepMaxTokens) {
                WidthStats& ws = width_stats[std::size_t(width)];
                ++ws.rounds;
                ws.seconds += r.seconds;
                ++ws.accepted[std::size_t(std::clamp(r.accepted, 0, model::kStepMaxTokens))];
                if (spec_stats >= 2) {
                    spec_trace += static_cast<char>('0' + choice.k);
                    spec_trace += static_cast<char>('0' + r.accepted);
                    spec_trace += choice.source == engine::SpecSource::Lookup ? 'L' : ' ';
                }
            }
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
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
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            std::copy(std::begin(r.draft_conf), std::end(r.draft_conf), block_conf.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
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
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
    } catch (...) {
        seq_.clear();
        seq_vision_.clear();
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
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
