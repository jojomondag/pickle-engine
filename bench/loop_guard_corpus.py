#!/usr/bin/env python3
"""Replays the loop guard's two rules (src/text/loop_guard.h) over recorded pi agent sessions.

usage: bench/loop_guard_corpus.py [sessions-dir]     (default ~/.pi/agent/sessions)

For every assistant turn it reads the thinking, the answer text and the tool-call arguments, and
prints per provider how many meet the Thinking rule and how many meet the Answer rule, and where
in the thinking the guard would have closed it. Use it before changing a threshold: the Thinking
rule should meet looping thinking only, and the Answer rule no recorded answer or tool call.

The functions below mirror RepeatTracker; on 10,206 records of 2026-12-05 they agreed with the
C++ on every one.
"""
import glob, json, os, sys
from collections import Counter

UNIT_CAP = 240
THINKING_WINDOW, THINKING_REPEATS = 32, 24
SAME_UNIT_REPEATS, PROSE_BYTES, PROSE_WORDS = 5, 12, 3
ANSWER_WINDOW, ANSWER_DISTINCT, ANSWER_MEAN_BYTES = 192, 16, 8


def units(text):
    """(unit, index of the character that ended it): a line, or a sentence ending in '. ', '! ', '? '."""
    line, esc = [], False
    for i, c in enumerate(text):
        sentence_end = c == " " and line and line[-1] in ".!?"
        escaped_newline = c == "n" and esc  # the two characters \n inside a JSON string
        if escaped_newline:
            line.pop()
        if c == "\n" or sentence_end or escaped_newline:
            unit = "".join(line).strip(" \t\r")
            if unit:
                yield unit, i
            line, esc = [], False
            continue
        esc = c == "\\" and not esc
        if len(line) < UNIT_CAP:
            line.append(c)
        else:
            esc = False


def is_prose(unit):
    """3 words or more (a word: two or more letters in a row, non-ASCII bytes count) in 12 bytes or more."""
    raw = unit.encode()
    if len(raw) < PROSE_BYTES:
        return False
    words = run = 0
    for byte in raw:
        if 65 <= byte <= 90 or 97 <= byte <= 122 or byte >= 128:
            run += 1
        else:
            words += run >= 2
            run = 0
    return words + (run >= 2) >= PROSE_WORDS


def thinking_trip(text):
    """Index of the character at which the Thinking rule is met, or None."""
    seen, repeats, total, recent = set(), [], 0, []
    for unit, end in units(text):
        repeats.append(unit in seen)
        seen.add(unit)
        total += repeats[-1]
        if len(repeats) > THINKING_WINDOW:
            total -= repeats[-THINKING_WINDOW - 1]
        if len(repeats) >= THINKING_WINDOW and total >= THINKING_REPEATS:
            return end
        prose = is_prose(unit)
        recent.append(unit if prose else None)
        del recent[:-THINKING_WINDOW]
        if prose and recent.count(unit) >= SAME_UNIT_REPEATS:
            return end
    return None


def answer_trip(text):
    """Index of the character at which the Answer rule is met, or None."""
    recent = []
    for unit, end in units(text):
        recent.append(unit)
        window = recent[-ANSWER_WINDOW:]
        if (len(window) == ANSWER_WINDOW and len(set(window)) <= ANSWER_DISTINCT
                and sum(len(u.encode()) for u in window) >= ANSWER_MEAN_BYTES * ANSWER_WINDOW):
            return end
    return None


def main():
    root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/.pi/agent/sessions")
    count, closed_at = Counter(), []
    for path in sorted(glob.glob(os.path.join(root, "*", "*.jsonl"))):
        try:
            rows = [json.loads(line) for line in open(path)]
        except (OSError, ValueError):
            continue
        for row in rows:
            message = row.get("message") or {}
            if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
                continue
            provider = message.get("provider", "?")
            parts = message["content"]
            thinking = "".join(p.get("thinking", "") for p in parts if p.get("type") == "thinking")
            texts = ["".join(p.get("text", "") for p in parts if p.get("type") == "text")]
            for p in parts:
                if p.get("type") == "toolCall":
                    raw = json.dumps(p.get("arguments"))
                    texts += [raw, raw.replace("\\n", "\n")]  # JSON-escaped and plain newlines
            if thinking:
                trip = thinking_trip(thinking)
                count[provider, "thinking turns"] += 1
                count[provider, "thinking turns that meet the Thinking rule"] += trip is not None
                if trip is not None:
                    closed_at.append(trip // 4)
            for text in texts:
                if text:
                    count[provider, "answers and tool calls"] += 1
                    count[provider, "answers and tool calls that meet the Answer rule"] += (
                        answer_trip(text) is not None)
    for key in sorted(count):
        print(f"{key[0]:22} {key[1]:52} {count[key]}")
    if closed_at:
        closed_at.sort()
        print(f"thinking closed after about {closed_at[len(closed_at) // 2]} tokens (median), "
              f"{closed_at[int(len(closed_at) * 0.9)]} (90th percentile), {closed_at[-1]} (latest)")


if __name__ == "__main__":
    main()
