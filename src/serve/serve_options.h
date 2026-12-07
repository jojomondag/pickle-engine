// Modified for qwengine from cinference:src/serve/serve_options.h @ 383e5db. See NOTICE.
// qwengine changes: engine flags shared via cli_common (pack, ctx, spec, CPU pool, ...); no media,
// context cache, concurrency, Responses store or request-log options.
#pragma once

#include "serve/cli_common.h"

#include <qwengine/types.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::serve {

// Protocol default when the client omits max_tokens. Engine independently clamps the request to
// its effective context capacity.
inline constexpr int kDefaultMaxTokens               = 8192;
inline constexpr std::size_t kDefaultMaxRequestBytes = 64ULL << 20;
inline constexpr std::string_view kDefaultModelId    = "qwen4-35b-a3b";

struct ServeOptions {
    bool help_requested = false;
    EngineOptions engine;
    std::string host = "127.0.0.1";
    int port         = 8002;
    std::string api_key; // empty => no auth
    std::string model_id = std::string(kDefaultModelId);
    std::uint32_t log_stats_interval_ms = 5000; // 0 disables periodic Engine stats logs
    std::size_t max_request_bytes       = kDefaultMaxRequestBytes;
    std::optional<bool> enable_thinking;
    std::optional<bool> preserve_thinking;
    std::optional<std::uint32_t> default_thinking_budget;
    // Close thinking that repeats itself, end an answer that does, and leave earlier turns' loops
    // out of the prompt (text/loop_guard.h). --no-loop-guard or PICKLE_LOOP_GUARD=0 turns it off.
    bool loop_guard        = true;
    // Give the model the thinking of its earlier turns again. Off: the prompt carries what the
    // earlier turns said and did, not how they thought. Why off: this model copies the manner of
    // the thinking it is shown. 24 recorded agent situations replayed on 2026-12-06 wrote 44,521
    // tokens and 1,046 "Hmm" / "let me reconsider" with the earlier thinking in the prompt, and
    // 8,391 tokens and 16 without it. --history-thinking or PICKLE_HISTORY_THINKING=1 turns it
    // on; a request that sets preserve_thinking=true gets it too.
    bool history_thinking  = false;
    // With history_thinking off: how much of each earlier turn's thinking stays, counted in bytes
    // from its start and ended at a sentence. 0 leaves none, which was the rule from 2026-12-06
    // 16:04 and taught the model to skip thinking: in pi's recorded sessions the share of
    // tool-call turns with no thinking went from 4 in 2,300 to 99 % that minute, and a run of
    // 1,400 repeated tool calls followed. 16 recorded situations replayed on 2026-12-07: no
    // thinking in 15 with none kept, 3 with 300 bytes kept, 2 with all of it kept (and then 5 of
    // 16 thought past 1,200 tokens, against 2 with 300 bytes). --history-thinking-chars N or
    // PICKLE_HISTORY_THINKING_CHARS=N sets it.
    int history_thinking_chars = 300;
    int default_max_tokens = kDefaultMaxTokens;
    bool enable_cors       = false; // permissive CORS headers for browser UIs
    // Process-level overrides layered between model/mode defaults and request fields.
    SamplingOverrides sampling_overrides;
    bool greedy        = false; // --greedy: force temperature 0 (exact argmax)
    LogLevel log_level = LogLevel::Info;
    // Process argv for the server-start record; --api-key values are redacted.
    std::vector<std::string> startup_argv;
};

ServeOptions parse_serve_options(int argc, char** argv);
std::string serve_usage_text(const char* argv0);

} // namespace qwengine::serve
