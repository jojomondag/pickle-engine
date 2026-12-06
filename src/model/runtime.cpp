#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "model/prefill_prof.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));
    CUDA_CHECK(cudaEventCreateWithFlags(&ple_done_evt_, cudaEventDisableTiming));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    try {
        SafetensorsModel sf(options_.model_dir);
        WeightsOptions wopt;
        wopt.dense_bf16       = options_.dense_bf16;
        wopt.load_mtp_experts = options_.mtp;
        wopt.read_threads     = options_.read_threads;
        weights_              = ModelWeights::load(sf, stream_, wopt);
        if (options_.enable_vision) {
            vision_encoder_ = VisionEncoder::try_load(sf, stream_);
        }

        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.). 32,768 rows (64 MiB) or 49,152 rows (96 MiB) stay L2-resident
                // on RTX 5090 while target verification always uses the full 248,320-row lm_head.
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            weights_.build_draft_head(vocab, stream_);
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_stamp_.assign(dims::kVocab, 0);
                dflash_supp_epoch_ = 1;
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        if (kernels::lm_screen_enabled() && !options_.dense_bf16) {
            weights_.build_lm_head_proxy(stream_);
            spdlog::info("Screened lm_head proxy: NVFP4 (~287 MiB), delta {:.2f}, cap {}",
                         kernels::lm_screen_delta(), kernels::lm_screen_cap());
        }

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos);

        StateOptions sopt;
        sopt.max_context = options_.max_context;
        sopt.kv_format   = options_.kv;
        sopt.has_mtp     = options_.mtp;
        sopt.has_dflash  = has_dflash;
        // RAM tier (PICKLE_RAM_KV): pinned host mirror for KV pages past the hot prefix.
        if (const char* env = std::getenv("PICKLE_RAM_KV")) {
            sopt.ram_tier = std::atoi(env) != 0;
            if (const char* hot = std::getenv("PICKLE_RAM_KV_HOT_TOKENS")) {
                const int v = std::atoi(hot);
                if (v > 0) sopt.ram_hot_tokens = v;
            }
            if (const char* cache = std::getenv("PICKLE_RAM_KV_CACHE_TOKENS")) {
                const int v = std::atoi(cache);
                if (v >= 0) sopt.ram_cache_tokens = v;
            }
            if (sopt.ram_tier)
                spdlog::info("RAM KV tier: hot {:.0f}K tokens in VRAM, {:.0f}K-token LRU cache, "
                             "cold pages in pinned host RAM",
                             double(sopt.ram_hot_tokens) / 1024,
                             double(sopt.ram_cache_tokens) / 1024);
        }
        state_           = std::make_unique<ModelState>(sopt);

        WorkspaceOptions wsopt;
        wsopt.max_tokens = options_.prefill_chunk;
        wsopt.logit_rows = options_.logit_rows;
        wsopt.max_blocks = (state_->capacity() + 3) / 4;
        wsopt.dense_bf16 = options_.dense_bf16;
        wsopt.has_dflash = has_dflash;
        workspace_       = std::make_unique<WorkspaceBuffer>(wsopt);

        cublas_ = std::make_unique<kernels::CublasLtContext>();

        const std::size_t ple_bytes =
            std::size_t(options_.prefill_chunk) * dims::kPleHeads * dims::kPleRowBytes;
        ple_buf_       = MappedHostBuffer(ple_bytes);
        input_staging_ = std::make_unique<PinnedHostBuffer>(
            sizeof(int32_t) * (6 * std::size_t(options_.prefill_chunk) + 128));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    ForwardContext ctx;
    ctx.weights          = &weights_;
    ctx.state            = state_.get();
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_staging_device();
    ctx.ple_weight_scale = ple_store_->weight_scale();
    ctx.dense_bf16       = options_.dense_bf16;
    ctx.fp8_path         = options_.fp8_path;
    ctx.cublas           = cublas_.get();
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash ? &dflash_weights_ : nullptr;
    forward_             = std::make_unique<Forward>(ctx);

    reset_sequence();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) {
            cudaStreamSynchronize(bg_stream_);
            cudaStreamDestroy(bg_stream_);
        }
        if (aux_stream_) {
            cudaStreamSynchronize(aux_stream_);
            cudaStreamDestroy(aux_stream_);
        }
        if (ple_done_evt_) cudaEventDestroy(ple_done_evt_);
        cudaStreamDestroy(stream_);
    }
}

void ModelRuntime::reset_sequence() {
    ++state_version_;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_    = io::NgramHistory::start(eos);
    position_   = 0;
    rope_delta_ = 0;
    last_rows_  = 0;
    reset_dflash_supplement();
}

EncodedVisionBatch ModelRuntime::encode_vision(std::span<const VisionImageInput> images,
                                               int32_t min_token_pos) {
    EncodedVisionBatch out;
    if (images.empty()) return out;
    if (!vision_encoder_) {
        throw RequestError(
            RequestErrorKind::InvalidRequest,
            options_.enable_vision
                ? "vision encoder weights (model.visual.*) are not present in this checkpoint"
                : "vision is disabled (--no-vision)");
    }
    int64_t total_tokens = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        total_tokens += img.token_count;
    }
    if (total_tokens == 0) return out;

    const std::size_t need_bytes =
        static_cast<std::size_t>(total_tokens) * dims::kVisionOutHidden * sizeof(__nv_bfloat16);
    if (vision_embed_buf_.bytes < need_bytes) {
        vision_embed_buf_ = DeviceBuffer(need_bytes);
    }
    auto* dev_base = static_cast<__nv_bfloat16*>(vision_embed_buf_.p);
    out.embeds     = dev_base;
    out.token_positions.reserve(static_cast<std::size_t>(total_tokens));

    int64_t cursor = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        vision_encoder_->encode_image(img.patches, img.grid_h, img.grid_w,
                                      dev_base + cursor * dims::kVisionOutHidden, stream_);
        for (int32_t k = 0; k < img.token_count; ++k) {
            out.token_positions.push_back(img.token_offset + k);
        }
        cursor += img.token_count;
    }
    return out;
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    if (++dflash_supp_epoch_ == 0) {
        std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
        dflash_supp_epoch_ = 1;
    }
    dflash_supp_count_     = 0;
    dflash_supp_write_pos_ = 0;
    dflash_supp_dirty_     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const uint32_t ep = dflash_supp_epoch_;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (dflash_supp_stamp_[std::size_t(tok)] == ep) continue;
        if (dflash_supp_count_ < kernels::kDflashMaxSupplement) {
            dflash_supp_ids_[std::size_t(dflash_supp_count_++)] = tok;
        } else {
            const int32_t old_tok = dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)];
            dflash_supp_stamp_[std::size_t(old_tok)]               = 0u;
            dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)]  = tok;
            dflash_supp_write_pos_ = (dflash_supp_write_pos_ + 1) % kernels::kDflashMaxSupplement;
        }
        dflash_supp_stamp_[std::size_t(tok)] = ep;
        dflash_supp_dirty_                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s) {
    if (!dflash_supp_dirty_ || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = dflash_supp_count_;
    if (dflash_supp_count_ > 0) {
        std::memcpy(stage + 4, dflash_supp_ids_.data(),
                    sizeof(int32_t) * std::size_t(dflash_supp_count_));
        CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(dflash_supp_count_),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    dflash_supp_dirty_ = false;
}

uint32_t ModelRuntime::next_seq() {
    ++state_version_;  // every first-token/decode/verify pass starts here
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const int32_t> tokens) {
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_ = history_.advanced(tokens.data(), int(tokens.size()), eos);
    position_ += int32_t(tokens.size());
    ++state_version_;
    note_dflash_tokens(tokens);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token, const VisionPrefillInput* vision) {
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    std::size_t done    = 0;
    bool ple_prefetched = false;  // exp-wz19: the next chunk's PLE rows were gathered already
    static const bool tier_debug = std::getenv("PICKLE_TIER_DEBUG") != nullptr;
    // PICKLE_PREFILL_OVERLAP=0 restores the fully synchronous chunk loop (A/B switch).
    static const bool overlap_on = [] {
        const char* v = std::getenv("PICKLE_PREFILL_OVERLAP");
        return !(v && v[0] == '0');
    }();
    const int32_t window =
        dflash_weights_.loaded() ? dflash_weights_.config().sliding_window : 0;
    const auto chunk_len = [&](std::size_t from, int32_t pos) {
        int32_t t =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - from));
        if (hooks && hooks->after_chunk && hooks->chunk_boundary > 0) {
            const int32_t b = hooks->chunk_boundary;
            t = std::min(t, b - pos % b);
        }
        return t;
    };
    while (done < tokens.size()) {
        // Snapshot hooks see exact chunk_boundary positions even with nondivisor chunk sizes.
        // (Cutting only where the hook needs it: every extra cut costs a whole chunk pass,
        // ~17-20 ms of fixed cost at any depth, and can push a 2048+ token warm delta into two
        // exact-path chunks.)
        const int32_t T = chunk_len(done, position_);
        const std::size_t next_done = done + std::size_t(T);
        const std::size_t remaining = tokens.size() - next_done;
        const bool last             = remaining == 0;
        const bool has_next         = !last || next_token.has_value();
        const int32_t next          = last ? next_token.value_or(0) : tokens[next_done];
        const int32_t next_T =
            (remaining > 0 && overlap_on && !tier_debug) ? chunk_len(next_done, position_ + T) : 0;
        // exp-wz19: the DFlash2 context ring keeps the last `window` positions only, so a chunk
        // that ends `window` or more tokens before the prompt end is overwritten before anyone
        // reads it. Still written when the chunk ends on a snapshot boundary (the ring is part of
        // the snapshot, so a restored prefix keeps exactly main's draft context).
        const bool at_boundary = hooks && hooks->after_chunk && hooks->chunk_boundary > 0 &&
                                 (position_ + T) % hooks->chunk_boundary == 0;
        const bool need_dflash_ctx =
            window > 0 && (!overlap_on || remaining < std::size_t(window) || at_boundary);
        if (tier_debug) std::fprintf(stderr, "[tier] chunk at token %zu (T=%d)\n", done, T);
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, vision, need_dflash_ctx,
                      ple_prefetched, next_T > 0 ? tokens.data() + next_done : nullptr, next_T);
        done = next_done;
        if (tier_debug) {
            const std::string v = state_->debug_tier_violation();
            if (!v.empty()) {
                std::fprintf(stderr, "[tier] violation after %zu tokens: %s\n", done, v.c_str());
            }
        }
    }
    PrefillProfiler::get().report();
    if (vision != nullptr) {
        rope_delta_ = vision->rope_delta;
    }
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, const VisionPrefillInput* vision,
                                 bool need_dflash_ctx, bool& ple_prefetched,
                                 const int32_t* next_tokens, int32_t next_T) {
    Workspace& w     = ws();
    const int32_t p0 = position_;
    ++state_version_;

    auto* stage = static_cast<int32_t*>(input_staging_->data());
    // PICKLE_PREFILL_TIMING=1: one line per chunk with host wall times (entry sync, PLE gather,
    // enqueue, GPU wait, hook) to separate per-call constants from per-token work.
    static const bool chunk_timing = [] {
        const char* e = std::getenv("PICKLE_PREFILL_TIMING");
        return e != nullptr && (e[0] == '1' || e[0] == '2');
    }();
    using TClock   = std::chrono::steady_clock;
    const auto tc0 = chunk_timing ? TClock::now() : TClock::time_point{};
    // After an overlapped previous chunk the host already waited for its layer kPleLayer (the
    // last reader of the staging buffers); the rest of that chunk is stream-ordered before ours.
    if (!ple_prefetched) CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto tc1 = chunk_timing ? TClock::now() : TClock::time_point{};
    auto& prof = PrefillProfiler::get();
    if (prof.on()) {
        prof.mark(stream_, "chunk_total");
        prof.mark(stream_, "h2d_ple");
    }
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));

    // Gather FP8 PLE rows from host RAM/mmap into host-mapped pinned staging before layer 1
    // (skipped if already done during the previous chunk's layers kPleLayer+1..).
    const auto tg0 = std::chrono::steady_clock::now();
    if (!ple_prefetched) ple_store_->gather_tokens(tokens, T, history_, ple_staging_host());
    ple_prefetched = false;
    const auto tg1 = std::chrono::steady_clock::now();
    if (prof.on()) {
        prof.add_us("ple_gather_host", PrefillProfiler::us_between<std::chrono::steady_clock>(tg0, tg1));
        prof.mark_end(stream_, "h2d_ple");
        prof.mark(stream_, "embed");
    }

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    static const bool tier_debug = std::getenv("PICKLE_TIER_DEBUG") != nullptr;

    if (vision != nullptr && vision->mrope_t != nullptr && vision->mrope_h != nullptr &&
        vision->mrope_w != nullptr) {
        const int32_t ld     = T + 1;
        int32_t* mrope_stage = pos + T;
        int32_t* dst_t       = mrope_stage;
        int32_t* dst_h       = mrope_stage + ld;
        int32_t* dst_w       = mrope_stage + 2 * ld;
        std::memcpy(dst_t, vision->mrope_t + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(dst_h, vision->mrope_h + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(dst_w, vision->mrope_w + p0, sizeof(int32_t) * std::size_t(T));
        // Slot T holds the 3D position of the block-start token (p0 / 4) * 4 for cross-chunk blocks.
        const int32_t blk_start = (p0 / 4) * 4;
        dst_t[T]                = vision->mrope_t[blk_start];
        dst_h[T]                = vision->mrope_h[blk_start];
        dst_w[T]                = vision->mrope_w[blk_start];
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, mrope_stage,
                                   sizeof(int32_t) * std::size_t(3 * ld), cudaMemcpyHostToDevice,
                                   stream_));
        io.mrope_pos = w.mrope_pos;
        io.mrope_ld  = ld;

        if (vision->total_vision_tokens > 0 && vision->vision_embeds != nullptr &&
            vision->vision_token_pos != nullptr) {
            const int32_t* vbegin = vision->vision_token_pos;
            const int32_t* vend   = vbegin + vision->total_vision_tokens;
            const int32_t* lo     = std::lower_bound(vbegin, vend, p0);
            const int32_t* hi     = std::lower_bound(lo, vend, p0 + T);
            const int32_t vcount  = static_cast<int32_t>(hi - lo);
            if (vcount > 0) {
                int32_t* vpos_stage = mrope_stage + 3 * ld;
                for (int32_t i = 0; i < vcount; ++i) vpos_stage[i] = lo[i] - p0;
                CUDA_CHECK(cudaMemcpyAsync(w.vision_chunk_pos, vpos_stage,
                                           sizeof(int32_t) * std::size_t(vcount),
                                           cudaMemcpyHostToDevice, stream_));
                const std::ptrdiff_t voff = lo - vbegin;
                io.vision_embeds =
                    vision->vision_embeds + std::size_t(voff) * dims::kVisionOutHidden;
                io.vision_chunk_pos = w.vision_chunk_pos;
                io.vision_count     = vcount;
            }
        }
    }

    forward_->embed(io, stream_);
    if (prof.on()) prof.mark_end(stream_, "embed");
    if (hooks && hooks->after_layer) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    const bool can_overlap_next = next_tokens != nullptr && next_T > 0 &&
                                  !(hooks && hooks->after_layer) && !(hooks && hooks->on_logits);
    if (prof.on()) prof.mark(stream_, "layers");
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        if (tier_debug) std::fprintf(stderr, "[tier] entering layer %d\n", l);
        forward_->layer(l, io, stream_);
        if (can_overlap_next && l == dims::kPleLayer) {
            CUDA_CHECK(cudaEventRecord(ple_done_evt_, stream_));
        }
        if (tier_debug) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            const std::string v = state_->debug_tier_violation();
            if (!v.empty())
                std::fprintf(stderr, "[tier] violation after layer %d (p0=%d, T=%d): %s\n", l, p0,
                             T, v.c_str());
        }
        if (hooks && hooks->after_layer) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        }
    }
    if (prof.on()) prof.mark_end(stream_, "layers");
    if (hooks && hooks->on_logits) {
        forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
        for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
            const int32_t rows = std::min(options_.logit_rows, T - r0);
            forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->on_logits(p0 + r0, rows, w.logits);
        }
    }
    if (prof.on()) prof.mark(stream_, "mtp_dflash");
    if (options_.mtp) {
        const int32_t cols = has_next ? T : T - 1;
        if (cols > 0) {
            StepIo mio        = io;
            mio.T             = cols;
            mio.tokens        = w.tokens + 1;
            mio.last_position = p0 + cols - 1;
            forward_->mtp_layer_prefill(w.X, mio, stream_);
        }
    }
    if (need_dflash_ctx) {
        forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
    }
    if (prof.on()) prof.mark_end(stream_, "mtp_dflash");

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_ = history_.advanced(tokens, T, eos);

    // exp-wz19: gather the next chunk's PLE rows on the host while the GPU runs this chunk's
    // layers kPleLayer+1.. (the event marks the last read of the staging buffers).
    if (can_overlap_next) {
        CUDA_CHECK(cudaEventSynchronize(ple_done_evt_));
        const auto tn0 = std::chrono::steady_clock::now();
        ple_store_->gather_tokens(next_tokens, next_T, history_, ple_staging_host());
        const auto tn1 = std::chrono::steady_clock::now();
        if (prof.on()) {
            prof.add_us("ple_gather_host", PrefillProfiler::us_between<std::chrono::steady_clock>(tn0, tn1));
        }
        ple_prefetched = true;
    }
    const auto tc2 = chunk_timing ? TClock::now() : TClock::time_point{};
    const bool need_sync = !can_overlap_next || (hooks && hooks->after_chunk) || prof.on();
    if (need_sync) CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto tc3 = chunk_timing ? TClock::now() : TClock::time_point{};
    if (prof.on()) {
        prof.mark_end(stream_, "chunk_total");
        prof.flush();
    }
    position_ += T;
    last_rows_ = T;
    if (hooks && hooks->after_chunk) {
        const auto th0 = std::chrono::steady_clock::now();
        hooks->after_chunk(position_);
        const auto th1 = std::chrono::steady_clock::now();
        if (prof.on())
            prof.add_us("snapshot_hook", PrefillProfiler::us_between<std::chrono::steady_clock>(th0, th1));
    }
    if (chunk_timing) {
        const auto ms = [](TClock::time_point a, TClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto tc4 = TClock::now();
        spdlog::info("chunktime p0={} T={} entry_sync={:.3f}ms gather={:.3f}ms enqueue={:.3f}ms "
                     "gpu_wait={:.3f}ms hook={:.3f}ms total={:.3f}ms",
                     p0, T, ms(tc0, tc1), ms(tc1, tg1), ms(tg1, tc2), ms(tc2, tc3), ms(tc3, tc4),
                     ms(tc0, tc4));
    }
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

bool ModelRuntime::snapshot_equals(const void* host) const {
    const auto* ref = static_cast<const unsigned char*>(host);
    std::vector<unsigned char> now;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    bool equal = true;
    for (const auto& r : state_->snapshot_regions()) {
        now.resize(r.bytes);
        CUDA_CHECK(cudaMemcpy(now.data(), r.data, r.bytes, cudaMemcpyDeviceToHost));
        equal = equal && std::memcmp(now.data(), ref, r.bytes) == 0;
        ref += (r.bytes + 255) / 256 * 256;
    }
    return equal;
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history, bool device_current) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (!(device_current && position == position_)) {
        ++state_version_;
        for (const auto& r : state_->snapshot_regions()) {
            CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
            src += (r.bytes + 255) / 256 * 256;
        }
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
}

namespace {

std::size_t kv_prefix_rows(int32_t tokens) {
    const std::size_t page = std::size_t(kernels::kQsaKvPageTokens);
    return (std::size_t(std::max(tokens, 0)) + page - 1) / page * page;
}

}  // namespace

std::size_t ModelRuntime::kv_prefix_bytes(int32_t tokens) const {
    const std::size_t rows = kv_prefix_rows(tokens);
    std::size_t total      = 0;
    // RAM tier: a KV plane's cold rows come from the mirror but pack into the same per-plane run,
    // so the device planes alone size the parked copy.
    for (const auto& p : state_->position_planes()) total += rows * p.bytes_per_token;
    return total;
}

void ModelRuntime::kv_prefix_copy(int32_t tokens, int32_t stored_tokens,
                                  std::span<void* const> chunks, std::size_t chunk_bytes,
                                  bool to_host) const {
    if (tokens < 0 || tokens > stored_tokens || stored_tokens > options_.max_context) {
        throw std::out_of_range("kv prefix tokens");
    }
    if (chunk_bytes == 0 || chunks.size() * chunk_bytes < kv_prefix_bytes(stored_tokens)) {
        throw std::invalid_argument("kv prefix chunks too small");
    }
    const std::size_t rows   = kv_prefix_rows(tokens);
    const std::size_t stored = kv_prefix_rows(stored_tokens);
    // RAM tier: the hot prefix copies by DMA with the device planes; the cold rows live in the
    // pinned host mirror and copy by host memcpy (both sides are host memory there).
    // Only KV planes (p.mirror >= 0) are tiered; block keys stay whole in VRAM.
    const std::size_t tier_hot_rows =
        state_->ram_mirror_device() == nullptr
            ? rows
            : std::min(rows, std::size_t(state_->ram_hot_pages()) *
                                  std::size_t(kernels::kQsaKvPageTokens));
    const auto devs    = state_->position_planes();
    const auto mirrors = state_->mirror_planes();
    std::size_t base         = 0;  // packed offset of the current plane in the host chunks
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (std::size_t pi = 0; pi < devs.size(); ++pi) {
        const auto& p = devs[pi];
        const bool tiered          = p.mirror >= 0 && std::size_t(p.mirror) < mirrors.size();
        const std::size_t hot_rows  = tiered ? tier_hot_rows : rows;
        const std::size_t cold_rows = rows - hot_rows;
        std::size_t left   = hot_rows * p.bytes_per_token;
        std::size_t at     = base;
        unsigned char* dev = p.data;
        while (left > 0) {
            const std::size_t in_chunk = at % chunk_bytes;
            const std::size_t n        = std::min(left, chunk_bytes - in_chunk);
            auto* host = static_cast<unsigned char*>(chunks[at / chunk_bytes]) + in_chunk;
            if (to_host) {
                CUDA_CHECK(cudaMemcpyAsync(host, dev, n, cudaMemcpyDeviceToHost, stream_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dev, host, n, cudaMemcpyHostToDevice, stream_));
            }
            dev += n;
            left -= n;
            at += n;
        }
        if (cold_rows > 0) {
            unsigned char* mem = static_cast<unsigned char*>(mirrors[std::size_t(p.mirror)].data);
            left = cold_rows * p.bytes_per_token;
            at   = base + hot_rows * p.bytes_per_token;
            while (left > 0) {
                const std::size_t in_chunk = at % chunk_bytes;
                const std::size_t n        = std::min(left, chunk_bytes - in_chunk);
                auto* host = static_cast<unsigned char*>(chunks[at / chunk_bytes]) + in_chunk;
                if (to_host) std::memcpy(host, mem, n);
                else         std::memcpy(mem, host, n);
                mem  += n;
                left -= n;
                at   += n;
            }
        }
        base += stored * p.bytes_per_token;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::kv_prefix_to_host(int32_t tokens, std::span<void* const> chunks,
                                     std::size_t chunk_bytes) const {
    kv_prefix_copy(tokens, tokens, chunks, chunk_bytes, true);
}

void ModelRuntime::kv_prefix_from_host(int32_t tokens, int32_t stored_tokens,
                                       std::span<void* const> chunks, std::size_t chunk_bytes) {
    ++state_version_;
    kv_prefix_copy(tokens, stored_tokens, chunks, chunk_bytes, false);
    // RAM tier: the mirror now holds this conversation's cold bytes; resident slots may still
    // serve the previous conversation's pages -> mark every cold page host-only again.
    if (state_->ram_mirror_device() != nullptr) state_->invalidate_cold_pages(stream_);
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE mmap " << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (vision_encoder_) {
        o << ", vision " << double(vision_encoder_->vram_bytes()) / kGiB << " GiB";
    }
    return o.str();
}

}  // namespace qwengine::model
