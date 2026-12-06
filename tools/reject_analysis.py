#!/usr/bin/env python3
"""Where are drafts rejected? Reads a PICKLE_ROUND_TRACE file (bench/agent-trace.sh) and classifies, per
round, the token at the first rejected position, and every reached draft position, into:
  special  - control tokens (<tool_call>, </tool_call>, <|im_end|>, ...)
  struct   - JSON/XML structure only (braces, brackets, quotes, colons, commas, '<', '>', '=', '/', whitespace)
  number   - digits only
  copy     - the token continues a verbatim span: the 4-gram ending at it occurs earlier in context+output
  free     - everything else (new text, new names)
Then offline ceilings (ESTIMATES, against the realized sampled path):
  oracle-lookup   each round gets max(DFlash accepted, longest prompt-lookup match), width cap 8
  splice          after the DFlash accepted prefix, continue with a suffix-lookup proposal (window 8/4/2)
  splice-wide     the same with a verify cap of 16 tokens (wider verify inside copied spans)
  fix-struct/fix-special  the rejected structure/special token is right: the round gains 1 token + the
                  continuation at the measured conditional acceptance (upper bound: all k-a)
usage: tools/reject_analysis.py <trace.jsonl> [--tokenizer <tiktoken.model>]
"""
import base64, json, os, sys
from collections import Counter, defaultdict

TK = os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe")
ranks = {}
for line in open(os.path.join(TK, "tiktoken.model"), "rb"):
    if line.strip():
        t, r = line.split()
        ranks[int(r)] = base64.b64decode(t)
specials = {}
try:
    cfg = json.load(open(os.path.join(TK, "tokenizer_config.json")))
    for k, v in (cfg.get("added_tokens_decoder") or {}).items():
        specials[int(k)] = v.get("content") if isinstance(v, dict) else str(v)
except Exception:
    pass


def text(t):
    if t in ranks:
        return ranks[t].decode("utf-8", "replace")
    return specials.get(t, f"<sp{t}>")


STRUCT = set('{}[]":,<>=/\\') | set(" \t\n\r")


def tclass(seq, p, grams):
    t = seq[p]
    if t not in ranks:
        return "special"
    s = text(t)
    if s and all(c in STRUCT for c in s):
        return "struct"
    if s.strip().isdigit():
        return "number"
    if p >= 3 and tuple(seq[p - 3:p + 1]) in grams and grams[tuple(seq[p - 3:p + 1])] < p:
        return "copy"
    return "free"


def lookup_propose(seq, end, n, index):
    """Suffix lookup like PromptLookup: longest of windows 8/4/2 ending at `end` (exclusive) that occurred
    earlier; propose the following n tokens."""
    for w in (8, 4, 2):
        if end < w:
            continue
        key = tuple(seq[end - w:end])
        occ = index[w].get(key)
        if occ is None:
            continue
        # most recent earlier occurrence whose end < end
        cands = [e for e in occ if e < end]
        if not cands:
            continue
        e = cands[-1]
        return seq[e:e + n]
    return []


def main():
    path = sys.argv[1]
    reqs = []
    cur = None
    for line in open(path):
        d = json.loads(line)
        if "ctx" in d:
            cur = {"ctx": d["ctx"], "rounds": []}
            reqs.append(cur)
        elif "end" in d:
            cur = None
        elif cur is not None:
            cur["rounds"].append(d)
    cls_off = Counter(); cls_acc = Counter(); rej = Counter(); lost = Counter()
    src = defaultdict(lambda: [0, 0, 0])  # rounds, drafted, accepted
    width_us = defaultdict(list)
    base_tok = base_us = 0.0
    oracle_tok = splice_tok = wide_tok = 0.0
    splice_us = wide_us = 0.0
    fix = {"struct": [0.0, 0.0], "special": [0.0, 0.0], "copy": [0.0, 0.0], "free": [0.0, 0.0], "number": [0.0, 0.0]}
    for rq in reqs:
        for r in rq["rounds"]:
            width_us[1 + r["k"]].append(r["us"])
    # per-width mean round time (measured in this trace) for the time model
    mean_us = {w: sum(v) / len(v) for w, v in width_us.items()}
    maxw = max(mean_us)
    def us_of(w):
        if w in mean_us:
            return mean_us[w]
        # linear extrapolation past the widest measured width (ESTIMATE)
        ws = sorted(mean_us)
        w1, w2 = ws[-2], ws[-1]
        slope = (mean_us[w2] - mean_us[w1]) / (w2 - w1)
        return mean_us[w2] + slope * (w - w2)
    for rq in reqs:
        seq = list(rq["ctx"])
        start = len(seq)
        for r in rq["rounds"]:
            seq.extend(r["t"])
        grams = {}
        for p in range(3, len(seq)):
            grams.setdefault(tuple(seq[p - 3:p + 1]), p)
        index = {w: defaultdict(list) for w in (8, 4, 2)}
        for w in (8, 4, 2):
            for e in range(w, len(seq) + 1):
                index[w][tuple(seq[e - w:e])].append(e)
        pos = start
        for r in rq["rounds"]:
            k, a, t, s = r["k"], r["a"], r["t"], r["s"]
            n_commit = len(t)
            src[s][0] += 1; src[s][1] += k; src[s][2] += a
            base_tok += n_commit; base_us += r["us"]
            if k > 0:
                for i in range(min(a + 1, k)):
                    c = tclass(seq, pos + i, grams)
                    cls_off[c] += 1
                    if i < a:
                        cls_acc[c] += 1
                if a < k:
                    c = tclass(seq, pos + a, grams)
                    rej[c] += 1
                    lost[c] += k - a
            # realized continuation after the anchor (this round's tokens and the following ones)
            cont = seq[pos:]
            # oracle best of (DFlash, lookup proposal logged by the engine), width as used
            lk = r.get("lk") or []
            m = 0
            while m < min(len(lk), 7) and m < len(cont) and lk[m] == cont[m]:
                m += 1
            oracle_tok += max(n_commit, min(m, 7) + 1)
            # splice: after the accepted prefix a, offline suffix lookup from that point
            for cap, acc_name in ((7, "splice"), (15, "wide")):
                got = a
                prop = []
                if a < cap:
                    prop = lookup_propose(seq, pos + a, cap - a, index)
                    mm = 0
                    while mm < len(prop) and pos + a + mm < len(seq) and prop[mm] == seq[pos + a + mm]:
                        mm += 1
                    got = a + mm
                width = 1 + (k if got <= a else max(k, min(cap, a + len(prop))))
                tok = got + 1
                if acc_name == "splice":
                    splice_tok += tok; splice_us += us_of(min(width, 8))
                else:
                    wide_tok += tok; wide_us += us_of(width)
            # fix-a-class: the rejected token was right; continuation at the measured mean acceptance
            if 0 < k and a < k:
                c = tclass(seq, pos + a, grams)
                fix[c][0] += k - a       # upper bound: the rest of the block accepted
                fix[c][1] += 1           # lower: just the one token
            pos += n_commit
    tot_rej = sum(rej.values()); tot_lost = sum(lost.values())
    print(f"requests {len(reqs)}, rounds {sum(v[0] for v in src.values())}, committed tokens {base_tok:.0f}")
    for s, (n, dr, ac) in sorted(src.items()):
        print(f"  source {s}: rounds {n}, drafted {dr}, accepted {ac}, acceptance {ac / dr if dr else 0:.3f}")
    print(f"  measured: tokens/round {base_tok / sum(v[0] for v in src.values()):.3f}, tok/s {base_tok / base_us * 1e6:.1f}")
    print("  round us by width: " + ", ".join(f"T{w}={mean_us[w]:.0f}(n{len(width_us[w])})" for w in sorted(mean_us)))
    print("\nclass     reached  accepted  cond.acc   rejections  share   lost-tokens  share")
    for c in ("struct", "special", "copy", "number", "free"):
        print(f"{c:8s} {cls_off[c]:8d} {cls_acc[c]:9d} {cls_acc[c] / cls_off[c] if cls_off[c] else 0:9.3f} "
              f"{rej[c]:11d} {100 * rej[c] / tot_rej if tot_rej else 0:6.1f}% {lost[c]:11d} "
              f"{100 * lost[c] / tot_lost if tot_lost else 0:6.1f}%")
    base_tps = base_tok / base_us * 1e6
    print("\nceilings (ESTIMATES vs the realized path; time from this trace's per-width round times):")
    print(f"  oracle best-of(DFlash, engine lookup proposal), same widths: tokens {oracle_tok / base_tok - 1:+.1%} "
          f"-> tok/s {oracle_tok / base_us * 1e6 / base_tps - 1:+.1%}")
    print(f"  splice suffix-lookup after DFlash prefix, cap 8:  tok/s {splice_tok / splice_us * 1e6 / base_tps - 1:+.1%} "
          f"(tokens {splice_tok / base_tok - 1:+.1%})")
    print(f"  splice + wider verify, cap 16 (T>8 time extrapolated): tok/s {wide_tok / wide_us * 1e6 / base_tps - 1:+.1%} "
          f"(tokens {wide_tok / base_tok - 1:+.1%})")
    for c, (ub, lb) in fix.items():
        if lb:
            print(f"  fix every '{c}' rejection: +{lb / base_tok:.1%} .. +{ub / base_tok:.1%} tokens at equal round time")


if __name__ == "__main__":
    main()
