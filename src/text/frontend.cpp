// Text frontend facade for Qwen4-35B-A3B.
// Parts adapted from cinference:src/models/qwen3_5/frontend/frontend.cpp and
// cinference:src/runtime/contract/sampling.cpp @ 383e5db (Apache-2.0). See NOTICE.
#include "text/frontend.h"

#include "core/model_dims.h"
#include "text/chat_template.h"
#include "text/image_processor.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace qwengine::text {
namespace {

using Json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr std::string_view kThinkClose = "</think>";
static_assert(kThinkingControl.ends_with(kCanonicalReasoningCloseSerialization));
constexpr std::size_t kMaxResourceBytes = 64ULL << 20;

// ---- incremental prompt preparation (PICKLE_PREP_INCREMENTAL, default on) --------------------
// An agent turn re-sends the whole conversation (100-200K tokens) plus one small new message.
// Rendering the full chat template and tokenizing the full text took ~38 ms at 172K tokens on
// every turn (PROGRESS.md, "per-turn fixed cost at depth"). For the Qwen4 compat template (pinned
// by its FNV-1a hash) the rendering of a message list is
//     header(effort, tools) + R(m0) + ... + R(m_n-1) + generation prompt,
// where R(mi) depends only on mi, the options, and (for tool-result ordering) the tool run it is
// in and that run's assistant; and reasoning stripping depends on the last user index only when
// preserve_thinking is false. So with a cached T_k = render(m[0:k], no generation prompt) and its
// token ids, render(m[0:n]) = T_k + body(render(m[k:n])) whenever m[k:n] starts no tool run that
// belongs to an assistant before k, and since body starts at a template "<|im_start|>" (a special
// token outside any literal span), tokens(T_k + body + gen) = tokens(T_k) + tokens(body) +
// tokens(gen). Every precondition is checked; anything else takes the full path.
// PICKLE_PREP_CHECK=1 also runs the full path on every request and compares (debug).
constexpr std::uint64_t kQwen4CompatTemplateFnv = 0x032c55d191c2e0f3ULL;
constexpr std::string_view kImStart             = "<|im_start|>";
constexpr std::size_t kPrepCacheEntries         = 8;
constexpr std::size_t kPrepCacheBytes           = 64ULL << 20;  // all entries together

std::uint64_t fnv1a64(std::string_view bytes) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char c : bytes) h = (h ^ c) * 0x100000001b3ULL;
    return h;
}

bool env_flag(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    return v == nullptr || *v == '\0' ? fallback : std::atoi(v) != 0;
}

bool same_message(const ChatMessage& a, const ChatMessage& b) {
    if (a.role != b.role || a.content != b.content || a.reasoning_content != b.reasoning_content ||
        a.tool_call_id != b.tool_call_id || a.parts.size() != b.parts.size() ||
        a.tool_calls.size() != b.tool_calls.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.parts.size(); ++i) {
        if (a.parts[i].kind != b.parts[i].kind || a.parts[i].text != b.parts[i].text ||
            a.parts[i].image_url != b.parts[i].image_url) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.tool_calls.size(); ++i) {
        if (a.tool_calls[i].id != b.tool_calls[i].id || a.tool_calls[i].name != b.tool_calls[i].name ||
            a.tool_calls[i].arguments_json != b.tool_calls[i].arguments_json) {
            return false;
        }
    }
    return true;
}

bool same_options(const PromptOptions& a, const PromptOptions& b) {
    return a.enable_thinking == b.enable_thinking && a.reasoning_effort == b.reasoning_effort &&
           a.preserve_thinking == b.preserve_thinking &&
           a.chat_template_kwargs_json == b.chat_template_kwargs_json && a.tool_jsons == b.tool_jsons;
}

bool inside_literal(std::span<const ByteSpan> spans, std::size_t pos) {
    for (const ByteSpan& sp : spans) {
        if (sp.begin <= pos && pos < sp.end) return true;
        if (sp.begin > pos) break;
    }
    return false;
}

// Cached state of one conversation: T_k = render(messages, no generation prompt) and its ids.
} // namespace

struct PrepEntry {
    PromptOptions options;
    std::vector<ChatMessage> messages;
    std::string text;
    std::vector<TokenId> tokens;
    std::optional<std::size_t> answer_end_token;  // last closed assistant inside `text`
    std::size_t bytes = 0;                        // approximate heap held, see entry_bytes
};

namespace {

std::size_t entry_bytes(const PrepEntry& e) {
    std::size_t b = sizeof(PrepEntry) + e.text.capacity() + e.tokens.capacity() * sizeof(TokenId) +
                    e.options.chat_template_kwargs_json.size();
    for (const std::string& t : e.options.tool_jsons) b += sizeof(std::string) + t.capacity();
    for (const ChatMessage& m : e.messages) {
        b += sizeof(ChatMessage) + m.content.capacity() + m.reasoning_content.capacity() +
             m.tool_call_id.capacity();
        for (const MessagePart& part : m.parts) {
            b += sizeof(MessagePart) + part.text.capacity() + part.image_url.capacity();
        }
        for (const ToolCall& c : m.tool_calls) {
            b += sizeof(ToolCall) + c.id.capacity() + c.name.capacity() + c.arguments_json.capacity();
        }
    }
    return b;
}

// Per-options constants: the header (system block) and the generation prompt.
struct PrepFrame {
    PromptOptions options;
    std::string header;
    std::string gen;
    std::vector<TokenId> gen_tokens;
};

std::string read_file(const std::filesystem::path& path, std::size_t max_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::invalid_argument("cannot read " + path.string());
    const auto size = file.tellg();
    if (size <= 0 || static_cast<std::uint64_t>(size) > max_bytes) {
        throw std::invalid_argument("file is empty or too large: " + path.string());
    }
    std::string bytes(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::invalid_argument("cannot read " + path.string());
    }
    return bytes;
}

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::string token_content(const Json& value) {
    if (value.is_string()) return value.get<std::string>();
    if (value.is_object() && value.contains("content") && value["content"].is_string())
        return value["content"].get<std::string>();
    return {};
}

// Qwen4 tokenizer_config.json semantics this frontend implements.
void validate_tokenizer_config(const Json& config) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) {
            throw std::invalid_argument(std::string("tokenizer_config.json: ") + what +
                                        " does not match the Qwen4 tokenizer");
        }
    };
    require(!config.value("add_bos_token", true), "add_bos_token");
    require(!config.value("add_prefix_space", true), "add_prefix_space");
    require(config.contains("pad_token") && token_content(config["pad_token"]) == "<|endoftext|>",
            "pad_token");
    require(config.contains("eos_token") && token_content(config["eos_token"]) == "<|im_end|>",
            "eos_token");
    require(!config.contains("bos_token") || config["bos_token"].is_null(), "bos_token");
    require(!config.value("split_special_tokens", false), "split_special_tokens");
    require(!config.value("clean_up_tokenization_spaces", false), "clean_up_tokenization_spaces");
    if (config.contains("tokenizer_class")) {
        require(config["tokenizer_class"] == "Qwen2Tokenizer" ||
                    config["tokenizer_class"] == "Qwen2TokenizerFast" ||
                    config["tokenizer_class"] == "TokenizersBackend",
                "tokenizer_class");
    }
}

nlohmann::ordered_json special_token_variables(const nlohmann::ordered_json& config) {
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    return tokens;
}

ChatRenderOptions render_options(const PromptOptions& options) {
    return ChatRenderOptions{
        .add_generation_prompt     = true,
        .enable_thinking           = options.enable_thinking,
        .reasoning_effort          = options.reasoning_effort,
        .preserve_thinking         = options.preserve_thinking,
        .chat_template_kwargs_json = options.chat_template_kwargs_json,
        .tool_jsons                = options.tool_jsons,
    };
}

[[noreturn]] void throw_context_length_exceeded(std::size_t tokens, std::uint32_t max_context) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       "prompt of " + std::to_string(tokens) +
                           " tokens exceeds max_context " + std::to_string(max_context));
}

StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

void validate(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F)
        throw std::invalid_argument("temperature must be in [0,2]");
    if (sampling.top_k < 1 || sampling.top_k > 20)
        throw std::invalid_argument("resolved top_k must be in [1,20]");
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F)
        throw std::invalid_argument("top_p must be in [0,1]");
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F)
        throw std::invalid_argument("min_p must be in [0,1]");
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F)
        throw std::invalid_argument("presence_penalty must be in [-2,2]");
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F)
        throw std::invalid_argument("frequency_penalty must be in [-2,2]");
}

} // namespace

class Frontend::Impl {
public:
    Impl(const std::filesystem::path& dir, FrontendOptions options)
        : tokenizer_json(read_file(dir / "tokenizer.json", kMaxResourceBytes)),
          tokenizer_config_json(read_file(dir / "tokenizer_config.json", kMaxResourceBytes)),
          generation_config_json(read_file(
              std::filesystem::exists(dir / "generation_config.json")
                  ? dir / "generation_config.json"
                  : dir.parent_path() / "generation_config.json",
              kMaxResourceBytes)),
          max_context(options.max_context) {
        if (max_context == 0) throw std::invalid_argument("frontend max_context must be nonzero");
        validate_tokenizer_config(
            parse_resource_json(tokenizer_config_json, "tokenizer_config.json"));
        (void)parse_resource_json(generation_config_json, "generation_config.json");
        tokenizer = std::make_shared<const Tokenizer>(TokenizerResources{
            tokenizer_json, tokenizer_config_json, generation_config_json});

        const auto template_path = options.chat_template_path.empty()
                                       ? dir / "chat_template.jinja"
                                       : options.chat_template_path;
        const std::string template_source = read_file(template_path, 16ULL << 20);
        // The cached prefix ends right before a template <|im_start|>; that cut is exact only
        // when the loaded tokenizer always splits there (no added token can run across it).
        incremental = fnv1a64(template_source) == kQwen4CompatTemplateFnv &&
                      tokenizer->splits_before(kImStart) &&
                      env_flag("PICKLE_PREP_INCREMENTAL", true);
        prep_check  = incremental && env_flag("PICKLE_PREP_CHECK", false);
        chat_template = std::make_unique<CompiledChatTemplate>(CompiledChatTemplate::resolve(
            template_source, template_path.string(),
            special_token_variables(nlohmann::ordered_json::parse(tokenizer_config_json))));

        if (tokenizer->default_stop_token_ids().empty()) {
            throw std::invalid_argument("generation_config.json has no eos_token_id");
        }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        std::vector<TokenId> encoded = tokenizer->encode(kThinkingControl);
        const std::string exact =
            tokenizer->decode(encoded, DecodeOptions{.skip_special_tokens = false});
        if (encoded.empty() || exact != kThinkingControl ||
            exact.find(kThinkClose) == std::string::npos) {
            throw std::invalid_argument(
                "tokenizer cannot present the canonical thinking control suffix");
        }
        for (const TokenId token : encoded) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(
                    "canonical thinking control suffix contains a default terminal token");
            }
        }
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(encoded));
    }

    RenderedChat render(const PromptInput& input, const PreparationControl& control) const {
        return chat_template->render(input.messages, render_options(input.options), control);
    }

    std::vector<TokenId> encode(const RenderedChat& rendered, std::size_t max_tokens) const {
        BoundaryEncodedText encoded = tokenizer->encode_with_boundaries(
            rendered.text, {}, EncodeOptions{.max_tokens = max_tokens}, rendered.literal_spans);
        return std::vector<TokenId>(encoded.input_ids.begin(), encoded.input_ids.end());
    }

    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string generation_config_json;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::unique_ptr<CompiledChatTemplate> chat_template;
    StopPolicy defaults;
    ModelSamplingDefaults sampling = kQwen4SamplingDefaults;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::uint32_t max_context = 0;

    // Incremental preparation (see kQwen4CompatTemplateFnv).
    bool incremental = false;
    bool prep_check  = false;
    mutable std::mutex prep_mu;
    mutable std::list<std::shared_ptr<const PrepEntry>> prep_cache;  // most recent first
    mutable std::list<std::shared_ptr<const PrepFrame>> prep_frames;
    mutable std::atomic<std::uint64_t> prep_hits{0};
    mutable std::size_t prep_bytes = 0;  // sum of prep_cache entries' bytes, under prep_mu
};

Frontend Frontend::load(const std::filesystem::path& tokenizer_dir, FrontendOptions options) {
    return Frontend(std::make_shared<const Impl>(tokenizer_dir, std::move(options)));
}

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

PreparedText Frontend::prepare_full(const PromptInput& input, const PreparationControl& control) const {
    check_preparation_control(control, "prompt preparation");
    const auto start = Clock::now();
    PreparedText result;
    result.tool_call_output = build_tool_call_output_contract(input.options.tool_jsons,
                                                              !input.options.tool_jsons.empty());

    // Collect any image URLs in message order and preprocess them on the caller thread.
    std::vector<ProcessedImage> processed_images;
    for (const auto& msg : input.messages) {
        for (const auto& part : msg.parts) {
            if (part.kind == MessagePart::Kind::ImageUrl) {
                check_preparation_control(control, "image preprocessing");
                processed_images.push_back(process_image_url(part.image_url));
            }
        }
    }

    RenderedChat rendered      = impl_->render(input, control);
    const auto rendered_at     = Clock::now();
    result.starts_in_reasoning = rendered.starts_in_reasoning;
    std::vector<std::size_t> byte_boundaries;
    if (rendered.last_assistant_end) byte_boundaries.push_back(*rendered.last_assistant_end);
    BoundaryEncodedText encoded = impl_->tokenizer->encode_with_boundaries(
        rendered.text, byte_boundaries, EncodeOptions{.max_tokens = static_cast<std::size_t>(
                                                     impl_->max_context) + 1U},
        rendered.literal_spans);
    std::vector<TokenId> raw_ids(encoded.input_ids.begin(), encoded.input_ids.end());
    if (rendered.last_assistant_end && !encoded.boundaries.empty()) {
        const TokenBoundaryResult& boundary = encoded.boundaries.front();
        if (boundary.exact_frontier) {
            result.answer_end_token = *boundary.exact_frontier;
        } else if (boundary.stable_frontier > 0) {
            result.answer_end_token = boundary.stable_frontier;
        }
    }
    check_preparation_control(control, "tokenization");

    if (processed_images.empty()) {
        result.token_ids = std::move(raw_ids);
        if (result.token_ids.size() > impl_->max_context) {
            throw_context_length_exceeded(result.token_ids.size(), impl_->max_context);
        }
    } else {
        // Expand each template-emitted <|image_pad|> (248056) into (grid_h/2)*(grid_w/2) copies.
        std::size_t total_extra = 0;
        for (const auto& img : processed_images) {
            total_extra += static_cast<std::size_t>(std::max<std::int32_t>(0, img.num_tokens() - 1));
        }
        std::vector<TokenId> expanded;
        expanded.reserve(raw_ids.size() + total_extra);
        result.images.reserve(processed_images.size());

        std::size_t img_idx = 0;
        for (std::size_t i = 0; i < raw_ids.size(); ++i) {
            const TokenId tok = raw_ids[i];
            if (tok == dims::kImagePadToken) {
                if (img_idx >= processed_images.size()) {
                    throw std::invalid_argument(
                        "prompt contains more <|image_pad|> placeholders than image parts");
                }
                const std::int32_t offset = static_cast<std::int32_t>(expanded.size());
                const std::int32_t count  = processed_images[img_idx].num_tokens();
                expanded.insert(expanded.end(), static_cast<std::size_t>(count),
                                dims::kImagePadToken);
                result.images.push_back(PreparedImage{
                    .image        = std::move(processed_images[img_idx]),
                    .token_offset = offset,
                    .token_count  = count,
                });
                ++img_idx;
            } else {
                expanded.push_back(tok);
            }
            if (expanded.size() > impl_->max_context) {
                throw_context_length_exceeded(expanded.size(), impl_->max_context);
            }
        }
        if (img_idx != processed_images.size()) {
            throw std::invalid_argument(
                "chat template did not emit <|image_pad|> for every image part");
        }
        result.token_ids = std::move(expanded);

        // Compute exact Qwen4-VL 3D mRoPE positions (matching HF / SGLang get_rope_index).
        const std::int32_t total_len = static_cast<std::int32_t>(result.token_ids.size());
        result.mrope_t.resize(static_cast<std::size_t>(total_len));
        result.mrope_h.resize(static_cast<std::size_t>(total_len));
        result.mrope_w.resize(static_cast<std::size_t>(total_len));
        std::int32_t st            = 0;
        std::int32_t max_pos_plus1 = 0;
        for (const auto& pimg : result.images) {
            const std::int32_t ed       = pimg.token_offset;
            const std::int32_t text_len = ed - st;
            for (std::int32_t i = 0; i < text_len; ++i) {
                const std::int32_t p = max_pos_plus1 + i;
                result.mrope_t[static_cast<std::size_t>(st + i)] = p;
                result.mrope_h[static_cast<std::size_t>(st + i)] = p;
                result.mrope_w[static_cast<std::size_t>(st + i)] = p;
            }
            const std::int32_t base = max_pos_plus1 + text_len;
            const std::int32_t gh   = pimg.image.grid_h / dims::kVisionSpatialMerge;
            const std::int32_t gw   = pimg.image.grid_w / dims::kVisionSpatialMerge;
            std::int32_t idx        = ed;
            for (std::int32_t h = 0; h < gh; ++h) {
                for (std::int32_t w = 0; w < gw; ++w) {
                    result.mrope_t[static_cast<std::size_t>(idx)] = base;
                    result.mrope_h[static_cast<std::size_t>(idx)] = base + h;
                    result.mrope_w[static_cast<std::size_t>(idx)] = base + w;
                    ++idx;
                }
            }
            max_pos_plus1 = base + std::max({std::int32_t(1), gh, gw});
            st            = ed + pimg.token_count;
        }
        for (std::int32_t i = st; i < total_len; ++i) {
            const std::int32_t p = max_pos_plus1 + (i - st);
            result.mrope_t[static_cast<std::size_t>(i)] = p;
            result.mrope_h[static_cast<std::size_t>(i)] = p;
            result.mrope_w[static_cast<std::size_t>(i)] = p;
        }
        const std::int32_t final_max_plus1 = max_pos_plus1 + (total_len - st);
        result.mrope_delta                 = final_max_plus1 - total_len;
    }

    result.rendered = std::move(rendered.text);
    const auto end  = Clock::now();
    result.stats.render_seconds   = std::chrono::duration<double>(rendered_at - start).count();
    result.stats.tokenize_seconds = std::chrono::duration<double>(end - rendered_at).count();
    result.stats.seconds          = std::chrono::duration<double>(end - start).count();
    return result;
}

namespace {

bool prep_eligible(const PromptInput& input) {
    if (input.options.preserve_thinking == std::optional<bool>(false)) return false;
    // The server always sends its kwargs as JSON; "{}" carries nothing extra for the template.
    const std::string& kw = input.options.chat_template_kwargs_json;
    if (!kw.empty() && kw != "{}") return false;
    for (const auto& msg : input.messages) {
        for (const auto& part : msg.parts) {
            if (part.kind == MessagePart::Kind::ImageUrl) return false;
        }
    }
    return !input.messages.empty();
}

} // namespace

// Header and generation prompt for these options, from two renders of a one-message dummy list.
static std::shared_ptr<const PrepFrame> prep_frame(const CompiledChatTemplate& tmpl,
                                                   const Tokenizer& tokenizer,
                                                   const PromptOptions& options,
                                                   std::mutex& mu,
                                                   std::list<std::shared_ptr<const PrepFrame>>& frames,
                                                   std::uint32_t max_context) {
    {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto& f : frames) {
            if (same_options(f->options, options)) return f;
        }
    }
    std::vector<ChatMessage> dummy(1);
    dummy[0].role = ChatRole::User;
    ChatRenderOptions ro0 = render_options(options);
    ro0.add_generation_prompt = false;
    const RenderedChat r0 = tmpl.render(dummy, ro0, {});
    const RenderedChat r1 = tmpl.render(dummy, render_options(options), {});
    constexpr std::string_view kDummy = "<|im_start|>user\n<|im_end|>\n";
    if (!r0.text.ends_with(kDummy) || !r1.text.starts_with(r0.text)) return nullptr;
    auto frame     = std::make_shared<PrepFrame>();
    frame->options = options;
    frame->header  = r0.text.substr(0, r0.text.size() - kDummy.size());
    frame->gen     = r1.text.substr(r0.text.size());
    if (!frame->gen.starts_with(kImStart)) return nullptr;
    BoundaryEncodedText g = tokenizer.encode_with_boundaries(
        frame->gen, {}, EncodeOptions{.max_tokens = static_cast<std::size_t>(max_context) + 1U}, {});
    frame->gen_tokens.assign(g.input_ids.begin(), g.input_ids.end());
    std::lock_guard<std::mutex> lock(mu);
    frames.push_front(frame);
    if (frames.size() > kPrepCacheEntries) frames.pop_back();
    return frame;
}

static void prep_insert(std::mutex& mu, std::list<std::shared_ptr<const PrepEntry>>& cache,
                        std::size_t& total, std::shared_ptr<PrepEntry> entry) {
    entry->bytes = entry_bytes(*entry);
    if (entry->bytes > kPrepCacheBytes) return;
    std::lock_guard<std::mutex> lock(mu);
    // Drop entries this one supersedes (same options, their messages a prefix of ours).
    for (auto it = cache.begin(); it != cache.end();) {
        const PrepEntry& e = **it;
        bool prefix = same_options(e.options, entry->options) &&
                      e.messages.size() <= entry->messages.size();
        for (std::size_t i = 0; prefix && i < e.messages.size(); ++i) {
            prefix = same_message(e.messages[i], entry->messages[i]);
        }
        if (prefix) total -= e.bytes;
        it = prefix ? cache.erase(it) : std::next(it);
    }
    total += entry->bytes;
    cache.push_front(std::move(entry));
    while (cache.size() > kPrepCacheEntries || total > kPrepCacheBytes) {
        total -= cache.back()->bytes;
        cache.pop_back();
    }
}

void Frontend::remember_prepared(const PromptInput& input, const PreparedText& full) const {
    if (!prep_eligible(input) || full.has_vision()) return;
    const auto frame = prep_frame(*impl_->chat_template, *impl_->tokenizer, input.options,
                                  impl_->prep_mu, impl_->prep_frames, impl_->max_context);
    if (!frame) return;
    const std::size_t ng = frame->gen_tokens.size();
    if (!full.rendered.ends_with(frame->gen) || full.token_ids.size() < ng ||
        !std::equal(frame->gen_tokens.begin(), frame->gen_tokens.end(), full.token_ids.end() - ng)) {
        return;
    }
    auto entry      = std::make_shared<PrepEntry>();
    entry->options  = input.options;
    entry->messages = input.messages;
    entry->text     = full.rendered.substr(0, full.rendered.size() - frame->gen.size());
    entry->tokens.assign(full.token_ids.begin(), full.token_ids.end() - ng);
    if (full.answer_end_token && *full.answer_end_token <= entry->tokens.size()) {
        entry->answer_end_token = full.answer_end_token;
    }
    prep_insert(impl_->prep_mu, impl_->prep_cache, impl_->prep_bytes, std::move(entry));
}

bool Frontend::prepare_incremental(const PromptInput& input, const PreparationControl& control,
                                   PreparedText& out, std::shared_ptr<PrepEntry>& next_entry) const {
    if (!prep_eligible(input)) return false;
    const auto start = Clock::now();
    const std::size_t n = input.messages.size();
    std::shared_ptr<const PrepEntry> entry;
    {
        std::lock_guard<std::mutex> lock(impl_->prep_mu);
        for (const auto& e : impl_->prep_cache) {
            if (e->messages.size() >= n || (entry && e->messages.size() <= entry->messages.size()) ||
                !same_options(e->options, input.options)) {
                continue;
            }
            bool prefix = true;
            for (std::size_t i = 0; prefix && i < e->messages.size(); ++i) {
                prefix = same_message(e->messages[i], input.messages[i]);
            }
            if (prefix) entry = e;
        }
    }
    if (!entry) return false;
    const std::size_t k = entry->messages.size();
    // The suffix must not start a tool run whose assistant lies in the cached prefix.
    bool seen_assistant = false;
    for (std::size_t i = k; i < n; ++i) {
        if (input.messages[i].role == ChatRole::Tool && !seen_assistant) return false;
        if (input.messages[i].role == ChatRole::Assistant) seen_assistant = true;
    }
    const auto frame = prep_frame(*impl_->chat_template, *impl_->tokenizer, input.options,
                                  impl_->prep_mu, impl_->prep_frames, impl_->max_context);
    if (!frame) return false;

    const std::vector<ChatMessage> suffix(input.messages.begin() + static_cast<std::ptrdiff_t>(k),
                                          input.messages.end());
    ChatRenderOptions ro0     = render_options(input.options);
    ro0.add_generation_prompt = false;
    const RenderedChat s0     = impl_->chat_template->render(suffix, ro0, control);
    const RenderedChat s1     = impl_->chat_template->render(suffix, render_options(input.options), control);
    const auto rendered_at    = Clock::now();
    const std::size_t h       = frame->header.size();
    if (!s0.text.starts_with(frame->header) || !s1.text.starts_with(s0.text) ||
        std::string_view(s1.text).substr(s0.text.size()) != frame->gen) {
        return false;
    }
    const std::string_view body = std::string_view(s0.text).substr(h);
    if (!body.starts_with(kImStart)) return false;
    for (const ByteSpan& sp : s0.literal_spans) {  // the anchor must be template text
        if (sp.begin < h + kImStart.size() && h < sp.end) return false;
    }
    std::vector<ByteSpan> spans;
    for (const ByteSpan& sp : s0.literal_spans) {
        if (sp.end <= h) continue;
        if (sp.begin < h) return false;
        spans.push_back({sp.begin - h, sp.end - h});
    }
    std::vector<std::size_t> boundaries;
    if (s1.last_assistant_end) {
        const std::size_t pos = *s1.last_assistant_end;
        if (pos < h || pos > s0.text.size()) return false;
        boundaries.push_back(pos - h);
    }
    BoundaryEncodedText enc = impl_->tokenizer->encode_with_boundaries(
        body, boundaries,
        EncodeOptions{.max_tokens = static_cast<std::size_t>(impl_->max_context) + 1U}, spans);
    const std::size_t base = entry->tokens.size();
    std::optional<std::size_t> answer_end = entry->answer_end_token;
    if (!boundaries.empty()) {
        if (enc.boundaries.empty()) return false;
        const TokenBoundaryResult& b = enc.boundaries.front();
        if (b.exact_frontier) {
            answer_end = base + *b.exact_frontier;
        } else if (b.stable_frontier > 0) {
            answer_end = base + b.stable_frontier;
        } else {
            return false;  // the full path would see a stable frontier inside the prefix
        }
    }
    check_preparation_control(control, "tokenization");

    out.tool_call_output = build_tool_call_output_contract(input.options.tool_jsons,
                                                           !input.options.tool_jsons.empty());
    out.token_ids.reserve(base + enc.input_ids.size() + frame->gen_tokens.size());
    out.token_ids.assign(entry->tokens.begin(), entry->tokens.end());
    out.token_ids.insert(out.token_ids.end(), enc.input_ids.begin(), enc.input_ids.end());
    out.token_ids.insert(out.token_ids.end(), frame->gen_tokens.begin(), frame->gen_tokens.end());
    // Too long: the full path rejects it with its own message and count.
    if (out.token_ids.size() > impl_->max_context) return false;
    out.starts_in_reasoning = s1.starts_in_reasoning;
    out.answer_end_token    = answer_end;
    out.rendered.reserve(entry->text.size() + body.size() + frame->gen.size());
    out.rendered.append(entry->text).append(body).append(frame->gen);

    auto next      = std::make_shared<PrepEntry>();
    next->options  = input.options;
    next->messages = input.messages;
    next->text     = out.rendered.substr(0, out.rendered.size() - frame->gen.size());
    next->tokens.assign(out.token_ids.begin(), out.token_ids.end() - static_cast<std::ptrdiff_t>(
                                                                         frame->gen_tokens.size()));
    next->answer_end_token = answer_end;
    next_entry             = std::move(next);  // published by prepare(), after any cross-check

    const auto end         = Clock::now();
    out.stats.render_seconds   = std::chrono::duration<double>(rendered_at - start).count();
    out.stats.tokenize_seconds = std::chrono::duration<double>(end - rendered_at).count();
    out.stats.seconds          = std::chrono::duration<double>(end - start).count();
    return true;
}

std::uint64_t Frontend::incremental_prepare_hits() const noexcept {
    return impl_->prep_hits.load(std::memory_order_relaxed);
}

bool Frontend::incremental_prepare_enabled() const noexcept { return impl_->incremental; }

std::size_t Frontend::incremental_prepare_cache_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->prep_mu);
    return impl_->prep_bytes;
}

PreparedText Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    if (!impl_->incremental) return prepare_full(input, control);
    check_preparation_control(control, "prompt preparation");
    PreparedText fast;
    std::shared_ptr<PrepEntry> next;
    bool ok = false;
    try {
        ok = prepare_incremental(input, control, fast, next);
    } catch (const RequestError&) {
        throw;
    } catch (const std::exception&) {
        ok = false;  // the full path reports the error, if it is one
    }
    if (ok) impl_->prep_hits.fetch_add(1, std::memory_order_relaxed);
    if (ok && !impl_->prep_check) {
        prep_insert(impl_->prep_mu, impl_->prep_cache, impl_->prep_bytes, std::move(next));
        return fast;
    }
    // Cross-check: the new entry is published only once it equals the full result; if the full
    // path throws, it is dropped with the exception.
    PreparedText full = prepare_full(input, control);
    if (ok) {
        const bool same = full.token_ids == fast.token_ids && full.rendered == fast.rendered &&
                          full.answer_end_token == fast.answer_end_token &&
                          full.starts_in_reasoning == fast.starts_in_reasoning;
        std::fprintf(stderr, "[prep-check] incremental %s full: %zu tokens\n",
                     same ? "==" : "!= (MISMATCH, cache cleared)", full.token_ids.size());
        if (same) {
            prep_insert(impl_->prep_mu, impl_->prep_cache, impl_->prep_bytes, std::move(next));
            return fast;
        }
        std::lock_guard<std::mutex> lock(impl_->prep_mu);
        impl_->prep_cache.clear();
        impl_->prep_bytes = 0;
        return full;
    }
    remember_prepared(input, full);
    return full;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return static_cast<std::uint32_t>(std::min<std::size_t>(
        prepare(std::move(input), control).token_ids.size(),
        std::numeric_limits<std::uint32_t>::max()));
}

std::string Frontend::render(const PromptInput& input, const PreparationControl& control) const {
    return impl_->render(input, control).text;
}

PreparedText Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    const auto start = Clock::now();
    if (token_ids.empty()) throw std::invalid_argument("prompt must contain at least one token");
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(token_ids.size(), impl_->max_context);
    }
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the vocabulary: " +
                                    std::to_string(token));
        }
    }
    PreparedText result;
    result.token_ids          = std::move(token_ids);
    result.allow_prefix_reuse = allow_prefix_reuse;
    result.stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    const auto ids = impl_->tokenizer->encode(text);
    return std::vector<TokenId>(ids.begin(), ids.end());
}

std::string Frontend::decode(std::span<const TokenId> ids, bool skip_special_tokens) const {
    return impl_->tokenizer->decode(ids, DecodeOptions{.skip_special_tokens = skip_special_tokens});
}

OutputSession Frontend::make_output_session(const PreparedText& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking) const {
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    return OutputSession(impl_->tokenizer, std::move(policy), output, prompt.starts_in_reasoning,
                         thinking, impl_->thinking_control, prompt.tool_call_output);
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

ResolvedSamplingParameters Frontend::resolve_sampling(const SamplingOverrides& overrides,
                                                      bool thinking,
                                                      std::uint64_t default_seed) const {
    const SamplingPreset& preset =
        impl_->sampling.for_mode(thinking ? SamplingMode::Thinking : SamplingMode::NonThinking);
    const float temperature    = overrides.temperature.value_or(preset.temperature);
    // An explicit temperature=0 requests exact greedy decoding; do not silently inherit nonzero
    // sampling penalties from the non-thinking preset unless the caller explicitly asked for them.
    const bool explicit_greedy = overrides.temperature.has_value() && !(temperature > 0.0F);
    ResolvedSamplingParameters resolved{
        .temperature       = temperature,
        .top_k             = overrides.top_k.value_or(preset.top_k),
        .top_p             = overrides.top_p.value_or(preset.top_p),
        .min_p             = overrides.min_p.value_or(preset.min_p),
        .presence_penalty  = overrides.presence_penalty.value_or(
            explicit_greedy ? 0.0F : preset.presence_penalty),
        .frequency_penalty = overrides.frequency_penalty.value_or(
            explicit_greedy ? 0.0F : preset.frequency_penalty),
        .seed              = overrides.seed.value_or(default_seed),
    };
    // The sampling kernels have an exact top-20 candidate domain; zero means "the cap".
    if (resolved.top_k == 0) { resolved.top_k = 20; }
    validate(resolved);
    return resolved;
}

const Tokenizer& Frontend::tokenizer() const noexcept { return *impl_->tokenizer; }

std::shared_ptr<const Tokenizer> Frontend::shared_tokenizer() const noexcept {
    return impl_->tokenizer;
}

std::span<const TokenId> Frontend::thinking_control_tokens() const noexcept {
    return *impl_->thinking_control;
}

} // namespace qwengine::text
