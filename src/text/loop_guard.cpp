#include "text/loop_guard.h"
#include <algorithm>
#include <array>
#include <bit>

namespace qwengine::text {
namespace {

std::uint64_t unit_hash(std::string_view text) noexcept {
    std::uint64_t hash = 0xcbf29ce484222325ULL; // FNV-1a
    for (const char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 0x100000001b3ULL;
    }
    return hash == 0 ? 1 : hash; // 0 marks an empty slot
}

bool is_blank(char c) noexcept { return c == ' ' || c == '\t' || c == '\r'; }

// Prose: long enough and with enough words to be a sentence, not "OK.", "}" or a code fence.
// A word is two or more letters in a row; bytes of a multi-byte character count as letters.
bool is_prose(std::string_view text) noexcept {
    if (text.size() < RepeatTracker::kProseBytes) { return false; }
    std::uint32_t words = 0;
    std::uint32_t run   = 0;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if ((byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || byte >= 0x80) {
            ++run;
        } else {
            words += run >= 2 ? 1U : 0U;
            run = 0;
        }
    }
    words += run >= 2 ? 1U : 0U;
    return words >= RepeatTracker::kProseWords;
}

} // namespace

bool RepeatTracker::seen_before(std::uint64_t hash) {
    if (seen_.empty()) { seen_.assign(1024, 0); }
    if ((seen_count_ + 1) * 10 > seen_.size() * 7) {
        std::vector<std::uint64_t> grown(seen_.size() * 2, 0);
        for (const std::uint64_t value : seen_) {
            if (value == 0) { continue; }
            std::size_t slot = value & (grown.size() - 1);
            while (grown[slot] != 0) { slot = (slot + 1) & (grown.size() - 1); }
            grown[slot] = value;
        }
        seen_ = std::move(grown);
    }
    std::size_t slot = hash & (seen_.size() - 1);
    while (seen_[slot] != 0) {
        if (seen_[slot] == hash) { return true; }
        slot = (slot + 1) & (seen_.size() - 1);
    }
    seen_[slot] = hash;
    ++seen_count_;
    return false;
}

void RepeatTracker::end_unit() {
    std::string_view text = unit_;
    while (!text.empty() && is_blank(text.front())) { text.remove_prefix(1); }
    while (!text.empty() && is_blank(text.back())) { text.remove_suffix(1); }
    if (text.empty()) {
        unit_.clear();
        return;
    }
    const std::uint64_t hash = unit_hash(text);
    ++units_;
    if (rule_ == RepeatRule::Thinking) {
        repeat_bits_ = (repeat_bits_ << 1) | (seen_before(hash) ? 1U : 0U);
        static_assert(kThinkingWindow < 64, "repeat_bits_ holds at least one window");
        ++window_units_;
        // (a) most of the window repeats earlier units.
        if (window_units_ >= kThinkingWindow &&
            static_cast<std::uint32_t>(std::popcount(recent_repeats())) >= kThinkingRepeats) {
            looping_ = true;
        }
        // (b) this prose unit stands kSameUnitRepeats times in the window.
        const bool prose = is_prose(text);
        recent_prose_[static_cast<std::size_t>((units_ - 1) % kThinkingWindow)] = prose ? hash : 0;
        if (prose && static_cast<std::uint32_t>(std::count(recent_prose_.begin(), recent_prose_.end(),
                                                           hash)) >= kSameUnitRepeats) {
            looping_ = true;
        }
    } else {
        if (recent_hash_.empty()) {
            recent_hash_.assign(kAnswerWindow, 0);
            recent_bytes_.assign(kAnswerWindow, 0);
        }
        const std::size_t slot = static_cast<std::size_t>((units_ - 1) % kAnswerWindow);
        recent_bytes_sum_ -= recent_bytes_[slot];
        recent_hash_[slot]  = hash;
        recent_bytes_[slot] = static_cast<std::uint16_t>(text.size());
        recent_bytes_sum_ += recent_bytes_[slot];
        if (units_ >= kAnswerWindow &&
            recent_bytes_sum_ >= std::uint64_t{kAnswerMeanBytes} * kAnswerWindow) {
            std::array<std::uint64_t, kAnswerWindow> sorted;
            std::copy(recent_hash_.begin(), recent_hash_.end(), sorted.begin());
            std::sort(sorted.begin(), sorted.end());
            const auto distinct = std::unique(sorted.begin(), sorted.end()) - sorted.begin();
            if (distinct <= static_cast<std::ptrdiff_t>(kAnswerDistinct)) { looping_ = true; }
        }
    }
    unit_.clear();
}

void RepeatTracker::feed(std::string_view bytes) {
    for (const char c : bytes) {
        const bool sentence_end = c == ' ' && !unit_.empty() &&
                                  (unit_.back() == '.' || unit_.back() == '!' ||
                                   unit_.back() == '?');
        // The two characters \n inside a JSON string (a tool call's arguments) end a line too.
        const bool escaped_newline = c == 'n' && escape_;
        if (escaped_newline) { unit_.pop_back(); }
        if (c == '\n' || sentence_end || escaped_newline) {
            end_unit();
            escape_ = false;
            continue;
        }
        escape_ = c == '\\' && !escape_;
        if (unit_.size() < kUnitCap) {
            unit_.push_back(c);
        } else {
            escape_ = false;
        }
    }
}

namespace {

// Feeds `text` to `tracker` until the Thinking rule is met. Returns the offset to cut at — where
// the first repeated unit of the window that met the rule starts, with the blank space before
// it dropped — or npos when the rule is never met.
std::size_t loop_cut(RepeatTracker& tracker, std::string_view text) {
    // unit_end[u % (window + 1)]: the offset just past the byte that ended unit u.
    std::array<std::size_t, RepeatTracker::kThinkingWindow + 1> unit_end{};
    const std::uint64_t base = tracker.units(); // units fed before this text
    for (std::size_t offset = 0; offset < text.size(); ++offset) {
        const std::uint64_t before = tracker.units();
        tracker.feed(text.substr(offset, 1));
        if (tracker.units() == before) { continue; }
        const std::uint64_t unit = tracker.units() - base; // 1-based within this text
        unit_end[unit % unit_end.size()] = offset + 1;
        if (!tracker.looping()) { continue; }
        // The window is the last kThinkingWindow units. Its first repeated unit starts where the
        // unit before that one ended; a window that reaches back before this text is cut at the
        // start. Rule (b) can be met before the window holds a repeat bit only if it holds none
        // at all, which cannot be: the unit that met it was seen before.
        const auto back = static_cast<std::uint64_t>(63 - std::countl_zero(tracker.recent_repeats()));
        std::size_t cut = unit > back + 1 ? unit_end[(unit - back - 1) % unit_end.size()] : 0;
        while (cut > 0 && (text[cut - 1] == '\n' || is_blank(text[cut - 1]))) { --cut; }
        return cut;
    }
    return std::string_view::npos;
}

} // namespace

std::string_view without_thinking_loop(std::string_view thinking) {
    RepeatTracker tracker(RepeatRule::Thinking);
    const std::size_t cut = loop_cut(tracker, thinking);
    return cut == std::string_view::npos ? thinking : thinking.substr(0, cut);
}

LoopFreeTurn without_loops(std::string_view thinking, std::string_view answer) {
    RepeatTracker tracker(RepeatRule::Thinking);
    const std::size_t cut = loop_cut(tracker, thinking);
    if (cut == std::string_view::npos) { return {thinking, answer}; }
    tracker.restart_window();
    const std::size_t answer_cut = loop_cut(tracker, answer);
    return {thinking.substr(0, cut),
            answer_cut == std::string_view::npos ? answer : answer.substr(0, answer_cut)};
}

} // namespace qwengine::text
