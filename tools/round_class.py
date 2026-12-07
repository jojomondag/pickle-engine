#!/usr/bin/env python3
"""Where are drafts rejected on agent turns? Reads PICKLE_ROUND_TRACE files and prints aggregates only
(no text): per round the source (N/M DFlash, L lookup, S splice, C forced control), width, drafts and
accepted, and the class of the TRUE token at the first rejected position:
  xml       tool-call structure: <tool_call>, </tool_call>, `<function=`, `<parameter=`, `>`, closing tags,
            the whitespace between tags (and JSON punctuation if a call is written as JSON)
  name      a function or parameter name inside `<function=NAME>` / `<parameter=NAME>`
  copy      a parameter value or prose token inside a >= 4-token span present verbatim in the prompt
            (file paths, identifiers, code lines copied from context)
  arg       other parameter-value text (new commands, new code, new strings)
  prose     other visible text outside tool calls
  think     thinking text (inside <think> .. </think>)
  think_end the </think> token
  eot       end of turn (<|im_end|>, <|endoftext|>)
Rounds without a rejection count as `none` (all drafts accepted) or `nodraft` (k = 0).

Lever ceilings are ORACLES against the realized (sampled) path, at the measured round times:
  lookup-choice  each round takes the better of its DFlash drafts and the engine's own lookup proposal
  splice-oracle  after the accepted DFlash prefix, a suffix-lookup tail (windows 8/4/2, most recent
                 occurrence, like PromptLookup) fills the block up to 7 drafts
  splice-conf    the same, split where the DFlash confidence first drops below 0.40 (today's greedy rule)
  fix-<class>    every draft position whose true token is of that class is drafted right (others as drafted)
usage: tools/round_class.py TRACE.jsonl [TRACE2 ...] [--group N] [--json OUT] [--min-ctx 10000]
"""
import argparse, base64, json, os, re, sys
from collections import Counter, defaultdict

TK = os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe")
RANKS = {}
for _line in open(os.path.join(TK, "tiktoken.model"), "rb"):
    if _line.strip():
        _t, _r = _line.split()
        RANKS[int(_r)] = base64.b64decode(_t)
SPECIAL = {}
for _k, _v in (json.load(open(os.path.join(TK, "tokenizer_config.json"))).get("added_tokens_decoder") or {}).items():
    SPECIAL[int(_k)] = _v.get("content") if isinstance(_v, dict) else str(_v)
THINK, THINK_END = 248068, 248069
TOOL, TOOL_END = 248058, 248059
EOT = {248044, 248046}
CLASSES = ["xml", "name", "copy", "arg", "prose", "think", "think_end", "eot"]
ROUND_CLASSES = CLASSES + ["none", "nodraft"]
DECODE_SHARE = 0.70   # decode share of a real turn's wall time (sup-real-profile replay: 70.5 %)


def tstr(t):
    if t in RANKS:
        return RANKS[t].decode("utf-8", "replace")
    return SPECIAL.get(t, "")


TAG = re.compile(r"<function=([^>\n]*)>|<parameter=([^>\n]*)>|</parameter>|</function>")


def label_generated(ctx, gen):
    """Class of every generated token (before the copy split): xml/name/val/prose/think/think_end/eot.
    Character spans are labelled on the whole realized text (tags found by regex inside each
    <tool_call> .. </tool_call>), and a token takes the label of its first non-whitespace character."""
    last_open = max((i for i in range(len(ctx) - 1, max(-1, len(ctx) - 64), -1) if ctx[i] == THINK), default=-1)
    last_close = max((i for i in range(len(ctx) - 1, max(-1, len(ctx) - 64), -1) if ctx[i] == THINK_END), default=-1)
    in_think = last_open > last_close
    labels = [None] * len(gen)
    # pass 1: specials, thinking, and tool-call token ranges
    in_tool, segs, cur = False, [], None
    # a tool call already opened by the prompt's first sampled token (nothink: `</think>\n\n<tool_call>`)
    tail = ctx[-8:]
    if TOOL in tail and TOOL_END not in tail[len(tail) - 1 - tail[::-1].index(TOOL):] and not in_think:
        in_tool, cur = True, []
        segs.append(cur)
    for i, t in enumerate(gen):
        if t in EOT:
            labels[i] = "eot"
        elif t == THINK_END:
            labels[i] = "think_end"; in_think = False
        elif t == THINK:
            labels[i] = "think"; in_think = True
        elif in_think:
            labels[i] = "think"
        elif t == TOOL:
            labels[i] = "xml"; in_tool = True; cur = []; segs.append(cur)
        elif t == TOOL_END:
            labels[i] = "xml"; in_tool = False
        elif in_tool:
            cur.append(i)
        else:
            labels[i] = "prose"
    # pass 2: inside each tool call, label characters
    for seg in segs:
        if not seg:
            continue
        strs = [tstr(gen[i]) for i in seg]
        text = "".join(strs)
        lab = ["xml" if c.isspace() else "val" for c in text]
        if "<function=" not in text:   # JSON-shaped call: punctuation is structure
            for j, c in enumerate(text):
                if c in '{}[]":,':
                    lab[j] = "xml"
        tags = list(TAG.finditer(text))
        for m in tags:
            for j in range(m.start(), m.end()):
                lab[j] = "xml"
            g = 1 if m.group(1) is not None else (2 if m.group(2) is not None else 0)
            if g:
                for j in range(m.start(g), m.end(g)):
                    lab[j] = "name"
        # parameter values: everything between <parameter=..> and the next </parameter> is a value,
        # except one newline right after the opening tag and one right before the closing tag
        for x, m in enumerate(tags):
            if m.group(2) is None:
                continue
            end = next((n.start() for n in tags[x + 1:] if n.group(0) == "</parameter>"), len(text))
            v0, v1 = m.end(), end
            if v0 < v1 and text[v0] == "\n":
                v0 += 1
            if v1 > v0 and text[v1 - 1] == "\n":
                v1 -= 1
            for j in range(v0, v1):
                lab[j] = "val"
        off = 0
        for i, st in zip(seg, strs):
            span = lab[off:off + len(st)]
            chars = text[off:off + len(st)]
            first = next((l for l, c in zip(span, chars) if not c.isspace()), span[0] if span else "xml")
            labels[i] = first
            off += len(st)
    return labels


def lookup_propose(index, seq, end, n):
    """PromptLookup: longest of windows 8/4/2 ending at `end` whose most recent earlier occurrence exists."""
    for w in (8, 4, 2):
        if end < w:
            continue
        occ = index[w].get(tuple(seq[end - w:end]))
        if not occ:
            continue
        cands = [e for e in occ if e < end]
        if cands:
            e = cands[-1]
            return seq[e:e + n], w
    return [], 0


def match_len(a, b):
    m = 0
    while m < len(a) and m < len(b) and a[m] == b[m]:
        m += 1
    return m


def analyse(reqs, us_of_width=None):
    R = {"rounds": Counter(), "us": Counter(), "src": defaultdict(lambda: [0, 0, 0, 0.0]),
         "reach": Counter(), "acc": Counter(), "copy_avail": Counter(), "copy_why": Counter(),
         "copy_splice": Counter(), "tok": 0, "us_total": 0.0, "n_rounds": 0,
         "oracle": Counter(), "otime": Counter(), "gen_class": Counter(), "requests": 0, "ctx": [], "think_req": 0}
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

    for rq in reqs:
        ctx = rq["ctx"]
        gen = [t for r in rq["rounds"] for t in r["t"]]
        seq = list(ctx) + gen
        start = len(ctx)
        base = label_generated(ctx, gen)
        R["requests"] += 1
        R["ctx"].append(len(ctx))
        if "think" in base:
            R["think_req"] += 1
        prompt4 = set()
        for q in range(0, len(ctx) - 3):
            prompt4.add(tuple(ctx[q:q + 4]))

        def in_prompt_span(p):
            for q in range(max(0, p - 3), p + 1):
                if q + 4 <= len(seq) and tuple(seq[q:q + 4]) in prompt4:
                    return True
            return False

        cls = []
        for j, b in enumerate(base):
            p = start + j
            if b in ("val", "prose"):
                cls.append("copy" if in_prompt_span(p) else ("arg" if b == "val" else "prose"))
            else:
                cls.append(b)
        for c in cls:
            R["gen_class"][c] += 1
        # suffix index over the whole sequence (only earlier occurrences are used)
        index = {w: defaultdict(list) for w in (8, 4, 2)}
        for w in (8, 4, 2):
            for e in range(w, len(seq) + 1):
                index[w][tuple(seq[e - w:e])].append(e)
        four = defaultdict(list)   # 4-gram start -> positions, for copy availability
        for q in range(len(seq) - 3):
            four[tuple(seq[q:q + 4])].append(q)
        pos = start
        for r in rq["rounds"]:
            k, a, t, s, us = r["k"], r["a"], r["t"], r["s"], r["us"]
            n = len(t)
            R["tok"] += n
            R["us_total"] += us
            R["n_rounds"] += 1
            sr = R["src"][s]; sr[0] += 1; sr[1] += k; sr[2] += a; sr[3] += us
            c_of = lambda p: cls[p - start] if 0 <= p - start < len(cls) else "eot"  # noqa: E731
            if k == 0:
                rc = "nodraft"
            elif a >= k:
                rc = "none"
            else:
                rc = c_of(pos + a)
            R["rounds"][rc] += 1
            R["us"][rc] += us
            for i in range(min(a + 1, k)):
                c = c_of(pos + i)
                R["reach"][c] += 1
                if i < a:
                    R["acc"][c] += 1
            cont = seq[pos:]
            drafts = r.get("d") or []
            # --- oracles (tokens per round at the measured time of the round)
            R["oracle"]["base"] += n
            lk = r.get("lk") or []
            m_lk = match_len(lk[:7], cont)
            R["oracle"]["lookup-choice"] += max(n, m_lk + 1) if s != "C" else n
            # time-adjusted: a round that switches to the lookup runs at the lookup proposal's width
            if s != "C" and m_lk + 1 > n:
                R["otime"]["lookup-choice"] += us_of(1 + min(len(lk), 7))
            else:
                R["otime"]["lookup-choice"] += us
            R["otime"]["base"] += us
            # splice after the accepted DFlash prefix
            if s in ("N", "M", "S") and k > 0 and a < k:
                prop, _ = lookup_propose(index, seq, pos + a, 7 - a)
                mm = match_len(prop, seq[pos + a:])
                R["oracle"]["splice-oracle"] += a + mm + 1
                R["otime"]["splice-oracle"] += us_of(min(8, max(1 + k, 1 + a + len(prop)))) if mm else us
                mc = r.get("mc") or []
                split = next((i for i, x in enumerate(mc[:k]) if x < 0.40), k)
                if split <= a and split < k:
                    prop2, _ = lookup_propose(index, seq, pos + split, 7 - split)
                    mm2 = match_len(prop2, seq[pos + split:])
                    R["oracle"]["splice-conf"] += max(split + mm2 + 1, split + 1) if prop2 else n
                else:
                    R["oracle"]["splice-conf"] += n
            else:
                R["oracle"]["splice-oracle"] += n
                R["oracle"]["splice-conf"] += n
                R["otime"]["splice-oracle"] += us
            # fix one class: positions whose true token is of class c are drafted right
            for c in CLASSES:
                if k == 0 or a >= k:
                    R["oracle"]["fix-" + c] += n
                    continue
                i = a
                while i < k:
                    p = pos + i
                    if p >= len(seq):
                        break
                    if (i < len(drafts) and drafts[i] == seq[p]) or c_of(p) == c:
                        i += 1
                    else:
                        break
                R["oracle"]["fix-" + c] += (i + 1) if i > a else n
            # --- copy availability at the rejection point
            if k > 0 and a < k:
                q = pos + a
                g = tuple(seq[q:q + 4])
                avail = len(g) == 4 and any(x < q for x in four.get(g, []))
                if avail:
                    R["copy_avail"][rc] += 1
                    if s == "L":
                        why = "lookup chosen, proposal wrong"
                    elif lk and m_lk > a:
                        why = "lookup matched, DFlash chosen"
                    elif lk:
                        why = "lookup at anchor diverged before"
                    else:
                        why = "no lookup match at anchor"
                    R["copy_why"][why] += 1
                    # from the rejection point itself (a splice there)
                    prop, w = lookup_propose(index, seq, q, 4)
                    if prop and prop[0] == seq[q]:
                        R["copy_splice"]["splice key finds it"] += 1
                    else:
                        best = 0
                        for x in four[g]:
                            if x >= q:
                                break
                            L = 0
                            while L < 8 and x - 1 - L >= 0 and seq[x - 1 - L] == seq[q - 1 - L]:
                                L += 1
                            best = max(best, L)
                        if best < 2:
                            R["copy_splice"]["key too short (<2 tokens match before)"] += 1
                        else:
                            R["copy_splice"]["key matches a different occurrence"] += 1
            pos += n
    R["mean_us"] = mean_us
    return R


def report(R, title):
    nr, tok, ust = R["n_rounds"], R["tok"], R["us_total"]
    out = {"title": title, "requests": R["requests"], "think_requests": R["think_req"], "rounds": nr, "tokens": tok,
           "ctx_min": min(R["ctx"]) if R["ctx"] else 0, "ctx_max": max(R["ctx"]) if R["ctx"] else 0}
    print(f"\n=== {title}: {R['requests']} requests ({R['think_req']} think), ctx {out['ctx_min']}-{out['ctx_max']}, "
          f"{nr} rounds, {tok} tokens, {tok / nr:.3f} tok/round, {tok / ust * 1e6:.0f} tok/s (round time)")
    print("  sources: " + ", ".join(f"{s}: {v[0]} rounds acc {v[2] / v[1] if v[1] else 0:.3f}" for s, v in sorted(R["src"].items())))
    print("  round us by width: " + ", ".join(f"T{w}={R['mean_us'][w]:.0f}" for w in sorted(R["mean_us"])))
    gc = R["gen_class"]; gt = sum(gc.values())
    print("  generated tokens by class: " + ", ".join(f"{c} {100 * gc[c] / gt:.1f}%" for c in CLASSES if gc[c]))
    print(f"  {'first-reject class':18s} {'rounds':>7s} {'%rounds':>8s} {'%time':>7s} {'reached':>8s} {'cond.acc':>8s}")
    out["classes"] = {}
    for c in ROUND_CLASSES:
        if not (R["rounds"][c] or R["reach"][c]):
            continue
        ca = R["acc"][c] / R["reach"][c] if R["reach"][c] else float("nan")
        print(f"  {c:18s} {R['rounds'][c]:7d} {100 * R['rounds'][c] / nr:7.1f}% {100 * R['us'][c] / ust:6.1f}% "
              f"{R['reach'][c]:8d} {ca:8.3f}")
        out["classes"][c] = {"rounds": R["rounds"][c], "pct_rounds": round(100 * R["rounds"][c] / nr, 1),
                             "pct_time": round(100 * R["us"][c] / ust, 1), "reached": R["reach"][c],
                             "cond_acc": round(ca, 3) if R["reach"][c] else None}
    rej = sum(R["rounds"][c] for c in CLASSES)
    av = sum(R["copy_avail"].values())
    print(f"  rejections {rej}; a >=4-token verbatim copy (earlier in context/output) was available at {av} "
          f"({100 * av / max(1, rej):.1f}%)")
    print("    by anchor lookup: " + ", ".join(f"{k} {v}" for k, v in R["copy_why"].most_common()))
    print("    by a lookup at the rejection point: " + ", ".join(f"{k} {v}" for k, v in R["copy_splice"].most_common()))
    out["copy_available"] = av; out["copy_why"] = dict(R["copy_why"]); out["copy_splice"] = dict(R["copy_splice"])
    base = R["oracle"]["base"]
    print(f"  {'oracle (equal round time)':26s} {'tok/round':>9s} {'decode':>8s} {'decode time saved':>18s} {'turn wall saved':>16s}"
          "   [time-adjusted decode]")
    out["oracles"] = {}
    for key in ["lookup-choice", "splice-oracle", "splice-conf"] + ["fix-" + c for c in CLASSES]:
        g = R["oracle"][key] / base - 1
        saved = 1 - 1 / (1 + g)
        adj = ""
        if R["otime"][key]:
            ga = (R["oracle"][key] / R["otime"][key]) / (base / R["otime"]["base"]) - 1
            adj = f"   [{100 * ga:+.1f}%]"
            out_adj = round(100 * ga, 1)
        else:
            out_adj = None
        print(f"  {key:26s} {R['oracle'][key] / nr:9.3f} {100 * g:+7.1f}% {100 * saved:17.1f}% {100 * saved * DECODE_SHARE:15.1f}%{adj}")
        out["oracles"][key] = {"tok_per_round": round(R["oracle"][key] / nr, 3), "decode_gain_pct": round(100 * g, 1),
                               "wall_saved_pct": round(100 * saved * DECODE_SHARE, 1),
                               "decode_gain_time_adjusted_pct": out_adj}
    out["tok_per_round"] = round(tok / nr, 3)
    out["tok_s_round_time"] = round(tok / ust * 1e6, 1)
    return out


def load(path, min_ctx):
    reqs, cur = [], None
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "ctx" in d:
            cur = {"ctx": d["ctx"], "rounds": []} if len(d["ctx"]) >= min_ctx else None
            if cur is not None:
                reqs.append(cur)
        elif "end" in d:
            cur = None
        elif cur is not None:
            cur["rounds"].append(d)
    return [r for r in reqs if r["rounds"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--group", type=int, default=0, help="also report per group of N consecutive requests")
    ap.add_argument("--min-ctx", type=int, default=10000)
    ap.add_argument("--json")
    ap.add_argument("--pool", help="also report all traces pooled under this name")
    ap.add_argument("--slice", help="FROM:TO, keep only these requests of every trace (0-based, after --min-ctx)")
    a = ap.parse_args()
    res = []
    pooled = []
    for path in a.traces:
        reqs = load(path, a.min_ctx)
        if a.slice:
            f, t = (int(x) if x else None for x in a.slice.split(":"))
            reqs = reqs[f:t]
        pooled += reqs
        name = os.path.basename(path).replace(".trace.jsonl", "")
        res.append(report(analyse(reqs), f"{name} (all)"))
        if a.group:
            for g in range(0, len(reqs), a.group):
                res.append(report(analyse(reqs[g:g + a.group]), f"{name} requests {g + 1}-{g + a.group}"))
    if a.pool:
        res.append(report(analyse(pooled), a.pool))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
