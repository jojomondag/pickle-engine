// Loop guard: notices when generated text has started to repeat itself.
//
// Why it exists. Of 1,210 recorded agent turns of Qwen4-35B-A3B on this engine (2026-12-05), 310
// had thinking that fell into a loop ("Let me run it." / "OK." / "Invoking bash.", or "Hmm. Let
// me reconsider." around the same few facts) and ran until the thinking budget cut it off. A loop
// left in the conversation is copied by the next turn: 96% of the turns after a looping turn
// looped too.
//
// What it measures. Text is cut into units: a line, or a sentence that ends in ". ", "! " or
// "? ". Two rules read them:
//   Thinking  either of two things is true. (a) Of the last 32 units, at least 24 are
//             word-for-word repeats of an earlier unit of the same thinking. (b) The unit just
//             written is prose (3 words or more, 12 bytes or more) and stands 5 times in the
//             last 32 units ("Let me reconsider - let do it." again and again between lines
//             that differ a little). The session then closes the thinking with the control
//             suffix the thinking budget uses, and the model answers or acts.
//             Until 2026-12-06 the rule was 48 repeats in 64 units. It met every loop, but late:
//             over 2,170 recorded turns of this model the 406 loops were closed at unit 94
//             (median), about a hundred lines of loop on the user's screen each time. (a)+(b)
//             meets the same 406 at unit 46, closes 137 more turns that were going round the
//             same sentence, and meets none of 140 thinking turns of another model.
//   Answer    the last 192 units hold at most 16 distinct ones and average 8 bytes or more. This
//             one is strict on purpose: an edit that repeats its old text, a table or a data
//             array must pass (the lowest recorded tool call has 134 distinct units in such a
//             window). The session then ends the request with finish_reason "length".
//   Carry     thinking that was closed by the first rule sometimes goes on in the answer ("Hmm.
//             Let me reconsider." for another 4,000 tokens, 1 in 24 replays of one recorded
//             turn). For such a request the Thinking rule keeps running over the answer's
//             prose, with what the thinking said counted as seen, until a tool call starts.
// without_thinking_loop() is the same Thinking rule applied to the thinking of earlier turns
// when a prompt is built. bench/loop_guard_corpus.py replays both rules over recorded sessions.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::text {

enum class RepeatRule : std::uint8_t { Thinking, Answer };

// Copyable on purpose: the output session previews every round on a copy.
class RepeatTracker {
public:
    static constexpr std::uint32_t kThinkingWindow  = 32;
    static constexpr std::uint32_t kThinkingRepeats = 24;
    // Rule (b): the same prose unit this many times within one window.
    static constexpr std::uint32_t kSameUnitRepeats = 5;
    static constexpr std::size_t kProseBytes        = 12;
    static constexpr std::uint32_t kProseWords      = 3;
    static constexpr std::uint32_t kAnswerWindow    = 192;
    static constexpr std::uint32_t kAnswerDistinct  = 16;
    static constexpr std::uint32_t kAnswerMeanBytes = 8;
    // Longer units keep their first kUnitCap bytes.
    static constexpr std::size_t kUnitCap = 240;

    explicit RepeatTracker(RepeatRule rule = RepeatRule::Thinking) : rule_(rule) {}

    void feed(std::string_view bytes);
    // Latches: stays true once the rule has been met.
    [[nodiscard]] bool looping() const noexcept { return looping_; }
    // Completed, non-empty units so far.
    [[nodiscard]] std::uint64_t units() const noexcept { return units_; }
    // Thinking rule: bit i is set when the unit i places before the latest one was a repeat.
    // Only the units of the current window (the last kThinkingWindow).
    [[nodiscard]] std::uint64_t recent_repeats() const noexcept {
        return repeat_bits_ & ((std::uint64_t{1} << kThinkingWindow) - 1);
    }
    // Thinking rule: starts a new window and forgets a met rule, but keeps what has been seen.
    // For text that goes on in the answer after its thinking was closed for looping.
    void restart_window() noexcept {
        repeat_bits_  = 0;
        window_units_ = 0;
        looping_      = false;
        recent_prose_.fill(0);
    }

private:
    void end_unit();
    [[nodiscard]] bool seen_before(std::uint64_t hash);

    RepeatRule rule_;
    std::string unit_;
    bool escape_         = false;
    bool looping_        = false;
    std::uint64_t units_ = 0;
    std::uint64_t window_units_ = 0; // units since the window was last restarted
    // Thinking: open-addressed set of the unit hashes seen (0 = empty slot), and one bit per
    // recent unit, set when the unit was a repeat.
    std::vector<std::uint64_t> seen_;
    std::size_t seen_count_    = 0;
    std::uint64_t repeat_bits_ = 0;
    // Thinking: the hashes of the last kThinkingWindow units, 0 where the unit was not prose.
    std::array<std::uint64_t, kThinkingWindow> recent_prose_{};
    // Answer: the last kAnswerWindow unit hashes and their byte lengths.
    std::vector<std::uint64_t> recent_hash_;
    std::vector<std::uint16_t> recent_bytes_;
    std::uint64_t recent_bytes_sum_ = 0;
};

// Thinking from an earlier turn with its loop cut off: the text up to the first repeated unit of
// the window that met the Thinking rule. Text that never met it is returned whole.
[[nodiscard]] std::string_view without_thinking_loop(std::string_view thinking);

// An earlier turn as the prompt should carry it. The thinking is cut as above. When it was cut,
// the answer is read as the live session reads it after closing looping thinking — the Thinking
// rule goes on over the answer, counting what the thinking said as seen — and is cut the same
// way if it kept the loop going. A turn whose thinking did not loop is returned whole.
struct LoopFreeTurn {
    std::string_view thinking;
    std::string_view answer;
};
[[nodiscard]] LoopFreeTurn without_loops(std::string_view thinking, std::string_view answer);

} // namespace qwengine::text
