// Modified for qwengine from cinference:src/serve/translate.h @ 383e5db. See NOTICE.
// qwengine changes: no media acquisition; prefix reuse is always requested (snapshot reuse).
#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "qwengine/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace qwengine::serve {

struct ResolvedPromptSemantics {
    std::optional<bool> enable_thinking;
    std::optional<qwengine::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    // Leave the looping part of earlier turns' thinking out of the prompt (text/loop_guard.h).
    bool drop_thinking_loops = false;
    // Leave the thinking of earlier assistant turns out of the prompt (ServeOptions::history_thinking).
    bool drop_history_thinking = false;
    // What stays of it then: this many bytes from its start (ServeOptions::history_thinking_chars).
    std::size_t history_thinking_chars = 0;
};

// The start of `thinking`, at most `max_bytes` long: cut between characters, and at the end of
// the last sentence or line when that keeps more than half.
std::string thinking_opening(std::string_view thinking, std::size_t max_bytes);

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server);

qwengine::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics);

// Public request options (output budget, thinking, stop policy, sampler). The sampler is
// resolved from the request's SamplingParams over the server overrides; --greedy forces exact
// argmax. An omitted seed becomes a fresh random seed per request.
qwengine::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics);

} // namespace qwengine::serve
