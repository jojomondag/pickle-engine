#pragma once
// PICKLE_FORCED_DRAFT: grammar-forced draft tokens on Qwen XML tool calls (queue item 7).
//
// Inside <tool_call> ... </tool_call> the format is
//   \n<function=NAME>\n(<parameter=KEY>\nVALUE\n</parameter>\n)*</function>\n</tool_call>
// with NAME and KEY from the request's tool schemas (parsed once from the <tools> block of the
// rendered prompt). Where every structural completion the grammar still allows starts with the
// same TOKEN (checked with the model's own tokenizer, completions that lead into a free value are
// probed with several value starts), that token is "forced" and can be put into the draft row.
// The target verifies every position, so this never changes what is generated; a forced draft is
// verified with a one-hot draft distribution (it is not drawn from the drafter).
//   1 = strict grammar states only;
//   2 = also near-forced states: "parameter>\n" after "\n</" inside a value, <|im_end|> after
//       </tool_call>.
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwengine::text { class Tokenizer; }

namespace qwengine::engine {

class ForcedDraft {
public:
    struct State {
        bool in_call  = false;  // after <tool_call>
        bool after_end = false; // directly after </tool_call>
        std::string text;       // decoded text after <tool_call>
    };

    explicit ForcedDraft(const text::Tokenizer& tokenizer, int mode);

    // Parses the tool schemas from the prompt (cached across requests with the same prefix).
    // Returns false when the prompt has no <tools> block (then nothing is ever forced).
    bool begin_request(std::span<const std::int32_t> prompt);
    [[nodiscard]] bool active() const noexcept { return !tools_.empty(); }

    void advance(State& s, std::int32_t token) const;
    // The forced next token after state s, or -1.
    std::int32_t forced(const State& s);

    std::uint64_t cache_hits = 0, cache_misses = 0;

private:
    struct Tool {
        std::string name;
        std::vector<std::string> props;
        std::vector<int> required;  // indices into props
    };
    struct Opt {
        int key;   // index into props, -1 = </function>
        std::string text;
    };
    std::vector<Opt> options(const Tool& t, std::uint32_t used) const;
    std::int32_t first_token_of(const std::vector<std::string>& completions);
    std::int32_t compute(const State& s);

    const text::Tokenizer& tok_;
    int mode_;
    std::int32_t tool_call_ = -1, tool_end_ = -1, im_end_ = -1;
    std::vector<Tool> tools_;
    std::vector<std::int32_t> schema_prefix_;  // prompt tokens up to </tools>, for the cache
    std::unordered_map<std::string, std::int32_t> cache_;
};

}  // namespace qwengine::engine
