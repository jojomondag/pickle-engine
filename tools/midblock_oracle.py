#!/usr/bin/env python3
"""Offline: MID-BLOCK copies. Would a lookup keyed INSIDE the draft block (after m DFlash drafts) raise tokens per
round? Reads PICKLE_ROUND_TRACE files (private token ids; prints AGGREGATES only), reuses lookup_key_oracle's index.

At each traced round start pos (context seq[:pos], DFlash block md, width k, realized continuation cont):
  splice at m (1 <= m < KMAX): drafts = md[:m] ++ tail, tail = the engine's lookup (windows 8/4/2, most recent
  occurrence, periodic continuation; PromptLookup::propose_tail semantics: occurrences end before the anchor) keyed
  on seq[:pos] ++ md[:m], len(tail) = KMAX - m. Accepted = lcp(md, cont) if that is < m, else m + lcp(tail, cont[m:]).
Estimator: the lookup part is verified one-hot, so lcp with the realized path is unbiased; the DFlash part uses
lcp(md, cont) (ESTIMATED: under the coupled verify a DFlash draft equal to the realized token is accepted only
with probability min(1, p/q); this overstates slightly). Round time = the trace's mean round time at that width.
Variants:
  ceiling      per round, the best of {as run, splice at any m} by tokens (hindsight)
  ceilingT     per round, the best by tokens per second of that round (hindsight)
  aM:N         realisable: the smallest m <= the round's DFlash width k (or <= 6 for L rounds) whose tail agrees with
               the DFlash block for its next N tokens (tail[:N] == md[m:m+N]) and reaches beyond k; else as run
  bM:B         realisable: the smallest m whose lookup key back-matches >= B tokens (key spans the block start);
               else as run
  rekeyB       the round after a rejection: switch to the anchor lookup at full width when its back-match is
               >= B tokens (the key covers the corrected token and the accepted prefix); else as run
usage: tools/midblock_oracle.py TRACE.jsonl [...] [--pool NAME]
"""
import argparse, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_class as rc  # noqa: E402
from lookup_key_oracle import Ctx, lcp, stop_cut, WINDOWS, KMAX, MATCH_LIMIT  # noqa: E402


def lookup_ext(X, pos, ext):
    """Engine lookup for the context seq[:pos] ++ ext (ext: speculative tokens). Returns (tail, window, match)."""
    seq = X.seq
    tot = pos + len(ext)
    at = (lambda i: seq[i] if i < pos else ext[i - pos])
    for w in WINDOWS:
        if tot < w + 1:
            continue
        key = tuple(at(i) for i in range(tot - w, tot))
        lst = X.idx[w].get(key)
        if not lst:
            continue
        lo, hi = 0, len(lst)
        while lo < hi:
            mid = (lo + hi) // 2
            if lst[mid] <= pos - 2:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            continue
        e = lst[lo - 1]
        m = 0
        while m < MATCH_LIMIT and m <= e and at(e - m) == at(tot - 1 - m):
            m += 1
        n = KMAX - len(ext)
        period = tot - 1 - e
        out = []
        for j in range(n):
            src = e + 1 + j
            out.append(at(src) if src < tot else out[j - period])
        return stop_cut(out), w, m
    return [], 0, 0


def analyse(reqs):
    width_us = defaultdict(list)
    for rq in reqs:
        for r in rq["rounds"]:
            if r["s"] != "C":
                width_us[1 + r["k"]].append(r["us"])
    mean_us = {w: sum(v) / len(v) for w, v in width_us.items() if v}

    def us_of(w):
        if w in mean_us:
            return mean_us[w]
        ws = sorted(mean_us)
        return mean_us[max([x for x in ws if x < w], default=ws[0])]

    tok, tim = Counter(), Counter()
    nrounds = 0
    fired = Counter()
    ctl = [0, 0.0]
    for rq in reqs:
        ctx = rq["ctx"]
        gen = [t for r in rq["rounds"] for t in r["t"]]
        seq = list(ctx) + gen
        X = Ctx(seq)
        pos = len(ctx)
        prev_rej = False
        for r in rq["rounds"]:
            k, a, t, s, us = r["k"], r["a"], r["t"], r["s"], r["us"]
            n = len(t)
            if s == "C":
                ctl[0] += n; ctl[1] += us
                pos += n
                continue
            nrounds += 1
            cont = seq[pos:pos + 64]
            L = len(cont)
            md = r.get("md") or []
            dm = lcp(md, cont)
            res = {"base": (n, us)}
            # splices
            sp = []   # (m, tail, match, tokens, us)
            for m in range(1, min(len(md), KMAX - 1) + 1):
                tail, w, mt = lookup_ext(X, pos, md[:m])
                if not tail:
                    continue
                g = (dm if dm < m else m + lcp(tail, cont[m:])) + 1
                g = min(g, L)
                sp.append((m, tail, mt, g, us_of(1 + m + len(tail))))
            best = (n, us)
            bestT = (n, us)
            for m, tail, mt, g, u in sp:
                if g > best[0]:
                    best = (g, u)
                if g / u > bestT[0] / bestT[1]:
                    bestT = (g, u)
            res["ceiling"] = best
            res["ceilingT"] = bestT
            lim = k if s == "M" else KMAX - 1
            for N in (1, 2, 3):
                pick = None
                for m, tail, mt, g, u in sp:
                    if m > lim:
                        break
                    if len(md) >= m + N and tail[:N] == md[m:m + N] and m + len(tail) > k:
                        pick = (g, u)
                        break
                res[f"a:{N}"] = pick or (n, us)
                fired[f"a:{N}"] += pick is not None
            for B in (4, 8, 16):
                pick = None
                for m, tail, mt, g, u in sp:
                    if m > lim:
                        break
                    if mt >= B and m + len(tail) > k:
                        pick = (g, u)
                        break
                res[f"b:{B}"] = pick or (n, us)
                fired[f"b:{B}"] += pick is not None
            pick = None   # ab: a:2 or b:8, whichever fires first
            for m, tail, mt, g, u in sp:
                if m > lim:
                    break
                if m + len(tail) > k and (mt >= 8 or (len(md) >= m + 2 and tail[:2] == md[m:m + 2])):
                    pick = (g, u)
                    break
            res["ab"] = pick or (n, us)
            fired["ab"] += pick is not None
            cur, cw, cm, ce = X.engine(pos)
            cur = stop_cut(cur)
            for B in (3, 4, 8):
                v = f"rekey{B}"
                if prev_rej and s == "M" and cur and cm >= B and len(cur) > k:
                    res[v] = (min(lcp(cur, cont) + 1, L), us_of(1 + len(cur)))
                    fired[v] += 1
                else:
                    res[v] = (n, us)
            for v, (g, u) in res.items():
                tok[v] += g; tim[v] += u
            prev_rej = k > 0 and a < k
            pos += n
    for v in list(tok):
        tok[v] += ctl[0]; tim[v] += ctl[1]
    return tok, tim, nrounds, fired


def report(tok, tim, nr, fired, title):
    bt, bu = tok["base"], tim["base"]
    print(f"=== {title}: {nr} rounds, base {bt / nr:.3f} tok/round, {bt / bu * 1e6:.0f} tok/s round time")
    print(f"  {'variant':10s} {'tok/round':>9s} {'gain':>7s} {'time-adj':>8s} {'fired':>7s}")
    for v in sorted(tok):
        if v == "base":
            continue
        g = tok[v] / bt - 1
        ga = (tok[v] / tim[v]) / (bt / bu) - 1
        print(f"  {v:10s} {tok[v] / nr:9.3f} {100 * g:+6.1f}% {100 * ga:+7.1f}% {100 * fired[v] / nr:6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--min-ctx", type=int, default=10000)
    ap.add_argument("--pool", default="pool")
    a = ap.parse_args()
    T, U, F = Counter(), Counter(), Counter()
    N = 0
    for p in a.traces:
        tok, tim, nr, fired = analyse(rc.load(p, a.min_ctx))
        T.update(tok); U.update(tim); F.update(fired); N += nr
        if len(a.traces) > 1:
            report(tok, tim, nr, fired, os.path.basename(p).replace(".trace.jsonl", ""))
    report(T, U, N, F, a.pool)


if __name__ == "__main__":
    main()
