#!/usr/bin/env python3
"""Why does the lookup miss copies from the prompt? Reads PICKLE_ROUND_TRACE files (private token ids; prints
AGGREGATES only) and, for every round where the realized continuation from the round start exists verbatim earlier
in the context (prompt ++ output so far) for >= 4 tokens AND that copy would have beaten the round's accepted count,
classifies what the engine's lookup did:
  a0  no key match, and not even the anchor token precedes any best occurrence (the copy has no left context)
  a1  no key match, but a 1-token key (the anchor) precedes a best occurrence (key order too long)
  b   matched an occurrence whose continuation diverges earlier than the best one (wrong occurrence)
  c   matched right (its proposal beats the accepted count) but the round used DFlash
  d   lookup chosen and every drafted token accepted, but a longer proposal / width would have taken more
For (b): occurrences of the 4-gram that starts the copy, and whether a best occurrence is the most recent one, the
one with the longest left-context agreement, or neither.
Oracle per class: that class's rounds get min(best copy, KMAX) accepted drafts (+1 correction), the rest unchanged
(round boundaries are not shifted; lookup drafts verified one-hot, so the realized path's common prefix with a
fixed draft estimates the accepted count without bias).
usage: tools/lookup_miss.py TRACE.jsonl [...] [--kmax 7]
"""
import argparse, json
from collections import Counter, defaultdict


def lcp(a, b, lim=10**9):
    m, n = 0, min(len(a), len(b), lim)
    while m < n and a[m] == b[m]:
        m += 1
    return m


def requests(path):
    req = None
    for line in open(path):
        d = json.loads(line)
        if "ctx" in d:
            req = {"ctx": d["ctx"], "rounds": []}
        elif "end" in d:
            if req:
                yield req
            req = None
        elif req is not None and "s" in d and d["s"] in ("M", "L"):
            req["rounds"].append(d)


def left_agree(seq, i, j, lim=256):
    """tokens equal going backwards from seq[i-1] and seq[j-1]"""
    m = 0
    while m < lim and i - 1 - m >= 0 and j - 1 - m >= 0 and seq[i - 1 - m] == seq[j - 1 - m]:
        m += 1
    return m


def analyse(paths, kmax, min_ctx):
    cls = Counter()
    gain = Counter()
    rounds = toks = 0
    occ_hist = Counter()
    bwhich = Counter()
    akey = Counter()
    for path in paths:
        for req in requests(path):
            ctx = req["ctx"]
            if len(ctx) < min_ctx:
                continue
            out = []
            for r in req["rounds"]:
                out.extend(r["t"])
            seq = ctx + out
            idx4 = defaultdict(list)
            for i in range(len(ctx) - 3):
                idx4[tuple(ctx[i:i + 4])].append(i)
            pos = len(ctx)                      # round start: seq[:pos] is the context, seq[pos-1] the anchor
            indexed = len(ctx) - 3
            for r in req["rounds"]:
                a, k, t = r["a"], r["k"], r["t"]
                rounds += 1
                toks += len(t)
                # index 4-grams fully inside seq[:pos]
                while indexed < pos - 3:
                    idx4[tuple(seq[indexed:indexed + 4])].append(indexed)
                    indexed += 1
                true = seq[pos:pos + 64]
                cand = idx4.get(tuple(true[:4]), []) if len(true) >= 4 else []
                best, bests = 0, []
                for j in cand:
                    m = lcp(seq[j:pos], true, 64)
                    if m > best:
                        best, bests = m, [j]
                    elif m == best:
                        bests.append(j)
                cap = min(best, kmax)
                if best < 4 or cap <= a:
                    pos += len(t)
                    continue
                lk = r["lk"]
                lkm = lcp(lk, true)
                if not lk:
                    c = "a1" if any(j > 0 and seq[j - 1] == seq[pos - 1] for j in bests) else "a0"
                    if c == "a0":
                        akey[left_agree(seq, pos, bests[-1], 8)] += 1
                elif r["s"] == "L":
                    c = "d" if a == len(r["d"]) and lkm >= len(r["d"]) else "b"
                elif lkm > a:
                    c = "c"
                else:
                    c = "b"
                if c == "b":
                    occ_hist[min(len(cand), 9)] += 1
                    recent = max(cand)
                    la = {j: left_agree(seq, j, pos) for j in cand}
                    longest = max(cand, key=lambda j: (la[j], j))
                    w = []
                    if recent in bests:
                        w.append("recent")
                    if longest in bests:
                        w.append("longest-left")
                    bwhich["+".join(w) or "neither"] += 1
                cls[c] += 1
                gain[c] += cap - a
                pos += len(t)
    return rounds, toks, cls, gain, occ_hist, bwhich, akey


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--kmax", type=int, default=7)
    ap.add_argument("--min-ctx", type=int, default=10000)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    rounds, toks, cls, gain, occ, bw, akey = analyse(a.traces, a.kmax, a.min_ctx)
    base = toks / rounds
    tot = sum(cls.values())
    print(f"=== {a.label}: {rounds} rounds, {toks} tokens, base {base:.3f} tok/round; copy-missed rounds {tot} "
          f"({100 * tot / rounds:.1f} % of rounds)")
    print("| class | rounds | share of missed copies | oracle tok/round (this class fixed alone) | gain |")
    print("|---|---|---|---|---|")
    for c in ("a0", "a1", "b", "c", "d"):
        n = cls[c]
        o = (toks + gain[c]) / rounds
        print(f"| {c} | {n} | {100 * n / max(tot, 1):.1f} % | {o:.3f} | {100 * (o / base - 1):+.1f} % |")
    o = (toks + sum(gain.values())) / rounds
    print(f"| all | {tot} | 100 % | {o:.3f} | {100 * (o / base - 1):+.1f} % |")
    print("b: occurrences of the copy's first 4-gram:", dict(sorted(occ.items())))
    print("b: which rule finds a best occurrence:", dict(bw))
    print("a0: left-context agreement of the best occurrence (tokens):", dict(sorted(akey.items())))


if __name__ == "__main__":
    main()
