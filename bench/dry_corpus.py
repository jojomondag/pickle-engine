#!/usr/bin/env python3
"""Teacher-forced replay of the thinking DRY penalty (src/engine/dry_penalty.h) over recorded sessions.

usage: bench/dry_corpus.py [--allowed N] [--mult M] [--base B] [--cap C] [--threshold T] [sessions-dir]
needs the `tokenizers` package (any venv) and the model's tokenizer.json.

For every recorded thinking text of the Qwen engines (pickleengine, qwengine) it tokenizes the
thinking and walks it token by token, computing the penalty DRY would put on the token the model
actually wrote next. It prints, per group:
  looping turns   (the loop guard's Thinking rule, bench/loop_guard_corpus.py): share in which DRY
                  bites (penalty >= threshold on the written token) before the guard trips, and how
                  many tokens before the trip it first bites;
  clean turns     share of turns and of tokens on which DRY would bite at all (the disturbance).
This does not say what the model would have written instead; it says where the penalty engages.
The penalty logic mirrors dry_penalty.cpp exactly (same matching, same caps).
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from loop_guard_corpus import thinking_trip  # noqa: E402

TOKENIZER = os.path.expanduser(
    "~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe/tokenizer-compat/tokenizer.json")


def dry_penalties(ctx, begin, allowed, mult, base, cap, max_match):
    """{token: penalty} for the token after ctx, matching only inside ctx[begin:] (dry_penalty.cpp)."""
    L = len(ctx)
    if L - begin < 2:
        return {}
    last = ctx[-1]
    best = {}
    for i in range(L - 2, begin - 1, -1):
        if ctx[i] != last:
            continue
        m = 1
        while m < max_match and i - m >= begin and ctx[i - m] == ctx[L - 1 - m]:
            m += 1
        if m >= allowed:
            t = ctx[i + 1]
            if m > best.get(t, 0):
                best[t] = m
    return {t: min(cap, mult * base ** (m - allowed)) for t, m in best.items()}


def penalty(m_best, count, a):
    """The penalty on a token whose longest repeat is m_best tokens and that ends `count` repeats
    of at least `allowed` tokens (dry_penalty.cpp: min_count 1 = classic DRY)."""
    if m_best < a.allowed or count < a.min_count:
        return 0.0
    return min(a.cap, a.mult * a.base ** min(40, m_best - a.allowed + count - a.min_count))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allowed", type=int, default=6)
    ap.add_argument("--mult", type=float, default=0.8)
    ap.add_argument("--base", type=float, default=1.75)
    ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--max-match", type=int, default=64)
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--window", type=int, default=1 << 30)
    ap.add_argument("--threshold", type=float, default=1.0)
    ap.add_argument("--providers", default="pickleengine,qwengine")
    ap.add_argument("--limit", type=int, default=0, help="at most this many thinking turns (0 = all)")
    ap.add_argument("root", nargs="?", default="~/.pi/agent/sessions")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    providers = set(a.providers.split(","))
    root = os.path.expanduser(a.root)
    loops = clean = 0
    loop_bitten, lead, loop_tokens_after_bite = 0, [], []
    clean_bitten_turns, clean_bitten_tokens, clean_tokens = 0, 0, 0
    turns = 0
    for path in sorted(glob.glob(os.path.join(root, "*", "*.jsonl"))):
        try:
            rows = [json.loads(line) for line in open(path)]
        except (OSError, ValueError):
            continue
        for row in rows:
            msg = row.get("message") or {}
            if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
                continue
            if msg.get("provider", "?") not in providers:
                continue
            thinking = "".join(p.get("thinking", "") for p in msg["content"] if p.get("type") == "thinking")
            if not thinking:
                continue
            turns += 1
            if a.limit and turns > a.limit:
                break
            trip_char = thinking_trip(thinking)
            enc = tok.encode(thinking, add_special_tokens=False)
            ids, offs = enc.ids, enc.offsets
            trip_tok = None
            if trip_char is not None:
                trip_tok = next((k for k, (s, e) in enumerate(offs) if e > trip_char), len(ids))
            n = len(ids) if trip_tok is None else trip_tok
            first_bite, bites = None, 0
            pairs = {}  # (ids[i], ids[i+1]) -> [i]: the occurrences that could be extended
            for p in range(1, n):
                if p >= 2:
                    pairs.setdefault((ids[p - 2], ids[p - 1]), []).append(p - 2)
                m_best, count = 0, 0
                for i in pairs.get((ids[p - 1], ids[p]), ()):
                    if p - 1 - i > a.window:
                        continue
                    m = 1
                    while m < a.max_match and i - m >= 0 and ids[i - m] == ids[p - 1 - m]:
                        m += 1
                    m_best = max(m_best, m)
                    count += m >= a.allowed
                pen = penalty(m_best, count, a)
                if pen >= a.threshold:
                    bites += 1
                    if first_bite is None:
                        first_bite = p
            if trip_tok is not None:
                loops += 1
                if first_bite is not None:
                    loop_bitten += 1
                    lead.append(trip_tok - first_bite)
            else:
                clean += 1
                clean_tokens += n
                clean_bitten_tokens += bites
                clean_bitten_turns += bites > 0
    lead.sort()
    print(f"params min_count={a.min_count} window={a.window} allowed={a.allowed} mult={a.mult} base={a.base} cap={a.cap} threshold={a.threshold}")
    print(f"looping turns {loops}: DRY bites before the guard in {loop_bitten} "
          f"({100.0 * loop_bitten / max(loops, 1):.1f}%), first bite "
          f"{lead[len(lead) // 2] if lead else '-'} tokens before the trip (median), "
          f"{lead[len(lead) // 10] if lead else '-'} (10th pct)")
    print(f"clean turns {clean}: DRY bites in {clean_bitten_turns} turns "
          f"({100.0 * clean_bitten_turns / max(clean, 1):.1f}%), on {clean_bitten_tokens} of {clean_tokens} "
          f"written tokens ({100.0 * clean_bitten_tokens / max(clean_tokens, 1):.3f}%)")


if __name__ == "__main__":
    main()
