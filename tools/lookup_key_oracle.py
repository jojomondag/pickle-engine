#!/usr/bin/env python3
"""Offline: would a better prompt-lookup KEY raise accepted tokens per round? Reads PICKLE_ROUND_TRACE files
(private token ids; this tool prints aggregates only) and, at every traced round start, re-runs the engine's
lookup (PromptLookup::propose: windows 8/4/2, most recent earlier occurrence, periodic continuation past the
anchor) and alternative keys over the context as it was (prompt ++ output so far), then scores each proposal
against the REALIZED path.

Estimator: for a draft fixed before the verify's random numbers and verified one-hot (q = 1), the realized
token path is a sample of the target whatever was drafted (the verify is exact), so
E[longest common prefix(draft, realized)] = E[accepted drafts]. Rounds are scored independently at their traced
start positions (the shift of later round boundaries is ignored). DFlash rounds keep their measured outcome.

Variants (proposal = up to 7 tokens):
  cur        the engine's proposal, recomputed (checked against the traced `lk`)
  longest    the occurrence with the longest backward match of the suffix (ties: most recent)  [(a)]
  top-N candidates (N = 2, 4, 8 by longest backward match, distinct continuations), chosen by
    hind     the best in hindsight (ceiling)
    agree    the longest common prefix with the round's DFlash draft `md` (ties: longest key)
    major    the continuation whose first 2 tokens are most frequent among ALL occurrences of the key
    recent   the most recent of the top-N
  outonly    occurrences inside this request's output first, else the engine's  [(c), the context already
             includes the output so far, so (c) is tested as a preference for the output]
Two ways to use a proposal per round:
  keep-choice  the engine's own source choice; only L rounds change their proposal (same width k)
  choice-X     plus a realisable switch to the lookup in a DFlash round when rule X fires (see --help text in
               code: agree2 = the proposal's first 2 tokens equal the DFlash draft's AND the proposal is longer
               than DFlash's chosen width; hindsight = the perfect choice, a ceiling)
Time: a round's time is the trace's mean round time at its width (per-width means over the same trace).
usage: tools/lookup_key_oracle.py TRACE.jsonl [...] [--pool NAME] [--min-ctx 10000] [--json OUT]
"""
import argparse, json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_class as rc  # noqa: E402

WINDOWS = (8, 4, 2)
KMAX = 7
MATCH_LIMIT = 128


def lcp(a, b):
    m = 0
    n = min(len(a), len(b))
    while m < n and a[m] == b[m]:
        m += 1
    return m


class Ctx:
    """Index over seq; queries only see occurrences whose window ends before the anchor (pos-1)."""

    def __init__(self, seq):
        self.seq = seq
        self.idx = {w: defaultdict(list) for w in WINDOWS}
        for w in WINDOWS:
            d = self.idx[w]
            for e in range(w - 1, len(seq)):          # e = last index of the window
                d[tuple(seq[e - w + 1:e + 1])].append(e)

    def back_match(self, e, pos, limit=MATCH_LIMIT):
        s = self.seq
        m = 0
        while m < limit and m <= e and s[e - m] == s[pos - 1 - m]:
            m += 1
        return m

    def cont(self, e, pos, n=KMAX):
        """Engine continuation after an occurrence ending at e, for a context of length pos."""
        s = self.seq
        period = pos - 1 - e
        out = []
        for j in range(n):
            src = e + 1 + j
            out.append(s[src] if src < pos else out[j - period])
        return out

    def occ(self, w, pos):
        """Earlier occurrences (window end e <= pos-2) of the window of length w ending at the anchor."""
        if pos < w + 1:
            return []
        lst = self.idx[w].get(tuple(self.seq[pos - w:pos]))
        if not lst:
            return []
        # bisect: e <= pos - 2
        lo, hi = 0, len(lst)
        while lo < hi:
            mid = (lo + hi) // 2
            if lst[mid] <= pos - 2:
                lo = mid + 1
            else:
                hi = mid
        return lst[:lo]

    def engine(self, pos):
        for w in WINDOWS:
            o = self.occ(w, pos)
            if o:
                e = o[-1]
                return self.cont(e, pos), w, self.back_match(e, pos), e
        return [], 0, 0, -1

    def candidates(self, pos, cap=4000):
        """All occurrences of the shortest window with their backward match length (capped), best first:
        longest match, then most recent. Returns list of (match, e)."""
        out = {}
        for w in WINDOWS:
            o = self.occ(w, pos)
            for e in o[-cap:]:
                if e not in out:
                    out[e] = self.back_match(e, pos)
        return sorted(((m, e) for e, m in out.items()), key=lambda x: (-x[0], -x[1]))


def stop_cut(prop, stops=rc.EOT):
    # the engine's until_stop: the proposal keeps the stop token and ends there
    for i, t in enumerate(prop):
        if t in stops:
            return prop[:i + 1]
    return prop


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
        lo = max([x for x in ws if x < w], default=ws[0])
        return mean_us[lo]

    tok = Counter()      # variant -> tokens
    tim = Counter()      # variant -> us
    bycls = defaultdict(Counter)   # variant -> class -> tokens gained vs base
    check = Counter()
    nrounds = 0
    lrounds = 0
    ctl = [0, 0.0]
    reachc = Counter()
    for rq in reqs:
        ctx = rq["ctx"]
        gen = [t for r in rq["rounds"] for t in r["t"]]
        seq = list(ctx) + gen
        start = len(ctx)
        X = Ctx(seq)
        base_lab = rc.label_generated(ctx, gen)
        prompt4 = {tuple(ctx[q:q + 4]) for q in range(len(ctx) - 3)}
        for j, b in enumerate(base_lab):
            if b in ("val", "prose"):
                p_ = start + j
                cp = any(q + 4 <= len(seq) and tuple(seq[q:q + 4]) in prompt4 for q in range(max(0, p_ - 3), p_ + 1))
                base_lab[j] = "copy" if cp else ("arg" if b == "val" else "prose")
        pos = start
        for r in rq["rounds"]:
            k, a, t, s, us = r["k"], r["a"], r["t"], r["s"], r["us"]
            n = len(t)
            nrounds += 1
            cont = seq[pos:]
            lab = base_lab[pos - start + a] if (k and a < k and pos - start + a < len(base_lab)) else ("none" if k else "nodraft")
            if s == "C":
                ctl[0] += n; ctl[1] += us
                pos += n
                continue
            cur, cw, cm, ce = X.engine(pos)
            cur = stop_cut(cur)
            lk = r.get("lk") or []
            check["rounds"] += 1
            if cur[:len(lk)] == lk and (len(lk) > 0) == (len(cur) > 0):
                check["lk_equal"] += 1
            cands = X.candidates(pos) if cur else []
            # distinct continuations, best key first
            seen, top = set(), []
            for m, e in cands:
                c = tuple(stop_cut(X.cont(e, pos)))
                if c in seen:
                    continue
                seen.add(c)
                top.append((m, e, list(c)))
                if len(top) >= 8:
                    break
            # majority over ALL occurrences of the key (first 2 tokens of the continuation)
            vote = Counter()
            for m, e in cands[:4000]:
                vote[tuple(seq[e + 1:e + 3]) if e + 2 < pos else tuple(X.cont(e, pos, 2))] += 1
            md = r.get("md") or []
            out_first = [(m, e) for m, e in cands if e >= start]
            props = {"cur": (cur, cm)}
            props["longest"] = (top[0][2], top[0][0]) if top else ([], 0)
            if out_first:
                m, e = max(out_first, key=lambda x: x[1])  # most recent occurrence inside the output
                props["outonly"] = (stop_cut(X.cont(e, pos)), m)
            else:
                props["outonly"] = (cur, cm)
            props["agreeR4"] = (cur, cm)
            for N in (2, 4, 8):
                T = top[:N]
                if not T:
                    for x in ("hind", "agree", "major", "recent"):
                        props[f"{x}{N}"] = ([], 0)
                    continue
                pick = {"hind": max(T, key=lambda c: lcp(c[2], cont)),
                        "agree": max(T, key=lambda c: (lcp(c[2], md), c[0])),
                        "major": max(T, key=lambda c: (vote[tuple(c[2][:2])], c[0])),
                        "recent": max(T, key=lambda c: c[1])}
                for x, c in pick.items():
                    props[f"{x}{N}"] = (c[2], c[0])
                if N == 4:
                    ag = pick["agree"]
                    props["agreeR4"] = (ag[2], ag[0]) if lcp(ag[2], md) > 0 else (cur, cm)
            props["hyb16"] = props["longest"] if (top and top[0][0] >= 16) else (cur, cm)
            if s == "L":
                lrounds += 1
            L = len(cont)

            def run_l(prop, w):
                return (min(min(lcp(prop[:w], cont), w) + 1, L), us_of(1 + w)) if w else (1, us_of(1))

            for name, (prop, pm) in props.items():
                # keep-choice: L rounds verify the new proposal at the same width
                if s == "L":
                    g, tu = run_l(prop, min(k, len(prop)) if prop else 0)
                else:
                    g, tu = n, us
                v = "keep:" + name
                tok[v] += g; tim[v] += tu; bycls[v][lab] += g - n
                # realisable switches to the lookup in a DFlash round (proposal longer than DFlash's width)
                fire = {
                    "agree1": bool(md) and prop[:1] == md[:1],
                    "agree2": len(md) >= 2 and prop[:2] == md[:2],
                    "agree3": len(md) >= 3 and prop[:3] == md[:3],
                    "key16": pm >= 16,
                    "key32": pm >= 32,
                    "a2|k16": (len(md) >= 2 and prop[:2] == md[:2]) or pm >= 16,
                }
                fire["agree1w"] = fire["agree1"]
                for rule, f in fire.items():
                    if s != "L" and prop and len(prop) > k and f:
                        w2 = len(prop) if rule != "agree1w" else min(len(prop), max(k + 1, lcp(prop, md) + 2))
                        g2, t2 = run_l(prop, w2)
                    else:
                        g2, t2 = g, tu
                    v = rule + ":" + name
                    tok[v] += g2; tim[v] += t2; bycls[v][lab] += g2 - n
                # perfect choice between the round as run and the proposal (ceiling)
                g3, t3 = n, us
                if prop:
                    gl, tl = run_l(prop, len(prop))
                    if gl > n:
                        g3, t3 = gl, tl
                v = "perfect:" + name
                tok[v] += g3; tim[v] += t3; bycls[v][lab] += g3 - n
            if k and a < k:
                q = pos + a
                g4 = tuple(seq[q:q + 4])
                best_any = max((lcp(c[2], cont) for c in top), default=0) + 1 if top else 1
                if props["cur"][0] and lcp(props["cur"][0], cont) + 1 > n:
                    why = "anchor lookup (current key) has it"
                elif best_any > n:
                    why = "another of the top-8 occurrences has it"
                elif len(g4) == 4 and any(e - 3 < q for e in X.idx[4].get(g4, [])):
                    why = "a >=4-token copy exists, not at the anchor key (mid-block key / splice)"
                else:
                    why = "no verbatim copy (drafter-only)"
                reachc[(lab, why)] += 1
            tok["base"] += n; tim["base"] += us
            pos += n
    for v in list(tok):
        tok[v] += ctl[0]; tim[v] += ctl[1]
    return {"tok": tok, "tim": tim, "bycls": bycls, "rounds": nrounds, "lrounds": lrounds, "check": check, "reach": reachc}


VARIANTS = None  # filled in main


def merge(results):
    out = {"tok": Counter(), "tim": Counter(), "bycls": defaultdict(Counter), "rounds": 0, "lrounds": 0,
           "check": Counter(), "reach": Counter()}
    for R in results:
        out["reach"].update(R["reach"]); out["tok"].update(R["tok"]); out["tim"].update(R["tim"]); out["check"].update(R["check"])
        out["rounds"] += R["rounds"]; out["lrounds"] += R["lrounds"]
        for v, c in R["bycls"].items():
            out["bycls"][v].update(c)
    return out


def report(R, title):
    nr = R["rounds"]
    bt, bu = R["tok"]["base"], R["tim"]["base"]
    print(f"\n=== {title}: {nr} rounds ({R['lrounds']} lookup rounds), base {bt / nr:.3f} tok/round, "
          f"{bt / bu * 1e6:.0f} tok/s round time; engine lookup reproduced in "
          f"{R['check']['lk_equal']}/{R['check']['rounds']} rounds")
    print(f"  {'variant':22s} {'tok/round':>9s} {'gain':>7s} {'time-adj':>8s}   gain by first-reject class (tokens/round x1000)")
    res = {"title": title, "rounds": nr, "base_tok_per_round": round(bt / nr, 3), "variants": {}}
    for v in sorted(R["tok"], key=lambda v: (v.split(":")[0], v)):
        if v == "base":
            continue
        tpr = R["tok"][v] / nr
        g = R["tok"][v] / bt - 1
        ga = (R["tok"][v] / R["tim"][v]) / (bt / bu) - 1
        cl = R["bycls"][v]
        cls = ", ".join(f"{c} {1000 * cl[c] / nr:+.0f}" for c in sorted(cl, key=lambda c: -abs(cl[c])) if cl[c])[:110]
        print(f"  {v:22s} {tpr:9.3f} {100 * g:+6.1f}% {100 * ga:+7.1f}%   {cls}")
        res["variants"][v] = {"tok_per_round": round(tpr, 3), "gain_pct": round(100 * g, 2),
                              "time_adjusted_pct": round(100 * ga, 2),
                              "gain_by_class_per_1000_rounds": {c: round(1000 * cl[c] / nr, 1) for c in cl if cl[c]}}
    rr = R["reach"]
    print("  rejected rounds by class of the true token, and what could have delivered it:")
    res["reach"] = {}
    for c in sorted({c for c, _ in rr}, key=lambda c: -sum(v for (x, _), v in rr.items() if x == c)):
        tot = sum(v for (x, _), v in rr.items() if x == c)
        parts = {w: v for (x, w), v in rr.items() if x == c}
        res["reach"][c] = parts
        print(f"    {c:6s} {tot:5d}: " + ", ".join(f"{w} {100 * v / tot:.0f}%" for w, v in sorted(parts.items(), key=lambda x: -x[1])))
    return res


def main():
    global VARIANTS
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--min-ctx", type=int, default=10000)
    ap.add_argument("--pool")
    ap.add_argument("--json")
    a = ap.parse_args()
    VARIANTS = []
    allr, out = [], []
    for p in a.traces:
        reqs = rc.load(p, a.min_ctx)
        R = analyse(reqs)
        allr.append(R)
        out.append(report(R, os.path.basename(p).replace(".trace.jsonl", "")))
    if a.pool:
        out.append(report(merge(allr), a.pool))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
