#pragma once

#include "serve/request_json.h"

#include <optional>
#include <string_view>

namespace qwengine::serve {

// Fast exact parser for request bodies (iter33-turn-fixed). An agent turn re-sends the whole
// conversation (~0.5 MB of JSON, almost all of it string content); nlohmann's lexer takes ~2.6 ms
// for it (character by character, plus a diagnostics copy of every token). This parser scans
// string runs in bulk and builds the same RequestJson value nlohmann would build: same types
// (unsigned / integer / float), same object order and duplicate-key rule, same UTF-8 and escape
// validation. It returns nullopt whenever it is not certain (any error, an integer of more than 18
// digits, a float strtod does not consume exactly, nesting deeper than 256); the caller then parses
// with nlohmann, which also produces the error message for invalid JSON.
std::optional<RequestJson> fast_parse_json(std::string_view text);

// Strict structural equality: same type at every node (unsigned 1 != integer 1), same object order.
bool json_identical(const RequestJson& a, const RequestJson& b);

} // namespace qwengine::serve
