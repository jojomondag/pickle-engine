#!/usr/bin/env python3
"""Offline oracle for queue item 7: forced-token fill of the draft row on tool-call output.

Reads PICKLE_ROUND_TRACE files (bench/agent-trace.sh; records: ctx, then rounds with k drafted, a accepted,
d = draft row used, t = committed tokens). For every reached draft position inside a tool call it decides,
with an FSM over the Qwen XML tool-call format
    <tool_call>\n<function=NAME>\n(<parameter=KEY>\nVALUE\n</parameter>\n)*</function>\n</tool_call>
and the request's tool schemas (parsed from the <tools> block in ctx), whether exactly ONE next token is legal.
"Legal token" is decided at TOKEN level: every structural completion still allowed by the grammar (all names /
keys consistent with the text so far, each followed by a set of probe value starts where a free value follows)
is tokenized with the model's own byte-level BPE (tiktoken ranks + the pre-tokenizer regex restricted to ASCII);
the position is forced only if every completion starts with the same token.

States (split in the report):
  hdr        "\\n<function=" up to the first name character
  name       name completion once the prefix picks one tool
  hdr_close  ">\\n" after the name
  p_open     "<parameter=" after a choice that the schema forces to be a parameter (required key missing)
  key        key completion once the prefix picks one key (schema keys not yet used)
  key_close  ">\\n" after the key
  f_close    "</function>\\n</tool_call>" once the closing is chosen or forced (no key left)
  v_close    after "\\n</" inside a value: "parameter>\\n" (HEURISTIC: a value may contain "\\n</"; the
             qwen3-coder parser treats "\\n</parameter>" as the terminator, so this is near-forced, not strict)
  end        <|im_end|> after </tool_call> (HEURISTIC: a second <tool_call> is also legal)

Simulation per round (ESTIMATE vs the realized sampled path; verification under the engine's sampler keeps the
realized token per position, so a draft token is accepted iff it equals the realized token):
  subst  the draft row keeps its width k; at every position i < k where the FSM (run on the realized prefix,
         which equals the draft prefix while all earlier positions were accepted) forces a token, the row
         carries the forced token instead of the proposal. a' = matching prefix of the new row.
  extend as subst, and if the row is fully accepted and forced tokens continue, append them (cap width 8);
         also for k == 0 rounds. Round time from this trace's per-width mean round times.
Only strict states are used unless --heuristic.
usage: tools/forced_draft_oracle.py <trace.jsonl> [...] [--heuristic] [--precision]
"""
import base64, json, os, re, sys
from collections import Counter, defaultdict

TK = os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe")
ranks = {}
for line in open(os.path.join(TK, "tiktoken.model"), "rb"):
    if line.strip():
        t, r = line.split()
        ranks[base64.b64decode(t)] = int(r)
inv = {r: t for t, r in ranks.items()}
cfg = json.load(open(os.path.join(TK, "tokenizer_config.json")))
specials = {int(k): (v.get("content") if isinstance(v, dict) else str(v))
            for k, v in (cfg.get("added_tokens_decoder") or {}).items()}
sp_id = {v: k for k, v in specials.items()}
TOOL_CALL, TOOL_END, IM_END = sp_id["<tool_call>"], sp_id["</tool_call>"], sp_id["<|im_end|>"]
END = "\x00"   # sentinel for the </tool_call> special token in completion strings

# ASCII restriction of the Qwen pre-tokenizer (structure, names and keys are ASCII)
PAT = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*"
                 r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def bpe(chunk: bytes):
    parts = [bytes([c]) for c in chunk]
    while len(parts) > 1:
        best, bi = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, bi = r, i
        if bi < 0:
            break
        parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
    return [ranks[p] for p in parts]


_tcache = {}


def tokenize(s: str):
    if s in _tcache:
        return _tcache[s]
    out = []
    for seg in s.split(END):
        for m in PAT.finditer(seg):
            out += bpe(m.group(0).encode())
        out.append(TOOL_END)
    out.pop()
    _tcache[s] = out
    return out


def tbytes(t):
    return inv[t] if t in inv else specials.get(t, "").encode()


def parse_tools(ctx):
    txt = b"".join(tbytes(t) for t in ctx[:6000]).decode("utf-8", "replace")
    m = re.search(r"<tools>\n(.*?)\n</tools>", txt, re.S)
    tools = {}
    if not m:
        return tools
    for line in m.group(1).splitlines():
        f = json.loads(line)["function"]
        p = f.get("parameters") or {}
        tools[f["name"]] = (list((p.get("properties") or {}).keys()), set(p.get("required") or []))
    return tools


PROBES = ["a", "A", "/", ".", "-", " ", "\n", "1", "_", "\"", "'", "(", "[", "{", "<", "*", "$", "#", "src"]


def body_state(X, tools):
    """X = text after <tool_call>. Returns (state, completions) where completions are strings to the next free
    region (suffixed by a probe) or to </tool_call> (END), or (state, None) inside free text / unknown."""
    H = "\n<function="
    if len(X) < len(H):
        if not H.startswith(X):
            return "bad", None
        return "hdr", [H[len(X):] + n + ">\n" + c for n in tools for c in after_hdr(tools, n, set())]
    if not X.startswith(H):
        return "bad", None
    rest = X[len(H):]
    j = rest.find(">")
    if j < 0:
        names = [n for n in tools if n.startswith(rest)]
        if not names:
            return "bad", None
        st = "name" if len(names) == 1 and rest else "hdr"
        return st, [n[len(rest):] + ">\n" + c for n in names for c in after_hdr(tools, n, set())]
    name = rest[:j]
    if name not in tools:
        return "bad", None
    rest = rest[j:]
    if len(rest) < 2:
        return "hdr_close", [">\n"[len(rest):] + c for c in after_hdr(tools, name, set())]
    if not rest.startswith(">\n"):
        return "bad", None
    rest = rest[2:]
    used = set()
    while True:
        # rest starts at a choice point: <parameter=KEY>\n or </function>\n</tool_call>
        opts = after_hdr(tools, name, used, raw=True)
        cons = [(lab, o) for lab, o in opts if o.startswith(rest) or rest.startswith(o)]
        full = [(lab, o) for lab, o in cons if rest.startswith(o)]
        if full:
            lab, o = full[0]
            if lab == "end":
                tail = rest[len(o):]
                return ("after_end", None) if tail else ("end_tok", None)
            key = lab
            rest = rest[len(o):]
            # value: free until "\n</parameter>\n"
            k = rest.find("\n</parameter>\n")
            if k < 0:
                # inside the value; near-forced close after "\n</" (heuristic)
                for pref in ("\n</parameter>", "\n</parameter", "\n</paramete", "\n</paramet", "\n</parame",
                             "\n</param", "\n</para", "\n</par", "\n</pa", "\n</p", "\n</"):
                    if rest.endswith(pref):
                        return "v_close", ["\n</parameter>\n"[len(pref):] + c
                                           for c in after_hdr(tools, name, used | {key})]
                return "free", None
            used.add(key)
            rest = rest[k + len("\n</parameter>\n"):]
            continue
        if not cons:
            return "bad", None
        labs = {lab for lab, _ in cons}
        if rest == "":
            if labs == {"end"}:
                st = "f_close"
            elif "end" not in labs:
                st = "p_open"
            else:
                st = "choice"
        elif "end" in labs and len(labs) == 1:
            st = "f_close"
        elif len(labs) == 1:
            st = "key" if len(rest) > len("<parameter=") else "p_open"
        elif "end" not in labs and len(rest) >= len("<parameter="):
            st = "key"
        else:
            st = "p_open" if "end" not in labs else "choice"
        if st == "key" and len(labs) == 1 and rest.endswith(next(iter(cons))[1][:-2]):
            st = "key_close"
        comp = []
        for lab, o in cons:
            tail = o[len(rest):]
            if lab == "end":
                comp.append(tail)
            else:
                comp += [tail + p for p in PROBES]
        return st, comp


def after_hdr(tools, name, used, raw=False):
    props, req = tools[name]
    opts = [(k, "<parameter=" + k + ">\n") for k in props if k not in used]
    if req <= used:
        opts.append(("end", "</function>\n" + END))
    if raw:
        return opts
    out = []
    for lab, o in opts:
        out += [o] if lab == "end" else [o + p for p in PROBES]
    return out


def forced_token(state, comp):
    if not comp:
        return None
    firsts = {tokenize(c)[0] for c in comp if c}
    if len(firsts) == 1 and all(c for c in comp):
        return next(iter(firsts))
    return None


class Fsm:
    """Per-request: map output position -> (state, forced token or None)."""
    def __init__(self, ctx, out, tools, heuristic):
        self.res = {}
        txt = None
        prev_end = False
        for p, tok in enumerate(out):
            # state BEFORE emitting out[p], given out[:p]
            st, ft = None, None
            if txt is not None:
                if prev_end:
                    st = "end"
                    ft = IM_END if heuristic else None
                else:
                    s, comp = body_state(txt, tools)
                    st = s
                    if comp is not None:
                        ft = forced_token(s, comp)
                        if s == "v_close" and not heuristic:
                            ft = None
            self.res[p] = (st, ft)
            # advance
            if tok == TOOL_CALL:
                txt, prev_end = "", False
            elif txt is not None:
                if tok == TOOL_END:
                    prev_end = True
                    txt = None if False else txt + END
                elif tok == IM_END:
                    txt, prev_end = None, False
                else:
                    if prev_end:
                        txt, prev_end = None, False
                    else:
                        txt += tbytes(tok).decode("utf-8", "replace")
        # first <tool_call> may be the last ctx token (the trace's ctx includes the prefill's first token)


def load(path):
    reqs, cur = [], None
    for line in open(path):
        d = json.loads(line)
        if "ctx" in d:
            cur = {"ctx": d["ctx"], "rounds": []}
            reqs.append(cur)
        elif "end" in d:
            cur = None
        elif cur is not None:
            cur["rounds"].append(d)
    return reqs


def analyse(paths, heuristic):
    width_us = defaultdict(list)
    allreqs = []
    for p in paths:
        rq = load(p)
        allreqs += rq
        for r in rq:
            for x in r["rounds"]:
                width_us[1 + x["k"]].append(x["us"])
    mean_us = {w: sum(v) / len(v) for w, v in width_us.items()}

    def us_of(w):
        if w in mean_us:
            return mean_us[w]
        ws = sorted(mean_us)
        lo = max([x for x in ws if x < w], default=ws[0])
        hi = min([x for x in ws if x > w], default=ws[-1])
        if lo == hi:
            return mean_us[lo]
        return mean_us[lo] + (mean_us[hi] - mean_us[lo]) * (w - lo) / (hi - lo)

    prec = Counter(); prec_ok = Counter()
    base_tok = base_us = sub_tok = ext_tok = ext_us = 0.0
    nrounds = 0; touched = 0; touched_ext = 0
    gain_by = Counter(); loss_by = Counter(); ext_gain_by = Counter()
    bad = 0
    for rq in allreqs:
        ctx = rq["ctx"]
        if not rq["rounds"]:
            continue
        tools = parse_tools(ctx)
        if not tools:
            continue
        out = [t for x in rq["rounds"] for t in x["t"]]
        # if ctx ends with <tool_call>, the call body starts at out[0]
        pre = [ctx[-1]] if ctx and ctx[-1] == TOOL_CALL else []
        fsm = Fsm(ctx, pre + out, tools, heuristic)
        off = len(pre)
        F = {p - off: v for p, v in fsm.res.items() if p >= off}
        for p, (st, ft) in F.items():
            if st == "bad":
                bad += 1
            if ft is not None:
                prec[st] += 1
                prec_ok[st] += (out[p] == ft)
        pos = 0
        for x in rq["rounds"]:
            k, a, t, d = x["k"], x["a"], x["t"], x.get("d") or []
            nrounds += 1
            base_tok += len(t); base_us += x["us"]
            real = out[pos:]
            # subst
            row = list(d[:k])
            for i in range(k):
                if i < len(real) and F.get(pos + i, (None, None))[1] is not None:
                    row[i] = F[pos + i][1]
            a2 = 0
            while a2 < k and a2 < len(real) - 1 and row[a2] == real[a2]:
                a2 += 1
            if a2 != a:
                touched += 1
                st0 = F.get(pos + min(a, a2), (None, None))[0]
                if a2 > a:
                    gain_by[st0] += a2 - a
                else:
                    loss_by[st0] += a - a2
            sub_tok += a2 + 1
            # extend: if the row is fully accepted, append forced tokens while they continue (cap width 8)
            a3, w = a2, k
            if a2 == k:
                i = k
                while 1 + i < 8 and i < len(real) and F.get(pos + i, (None, None))[1] is not None:
                    w = i + 1
                    if F[pos + i][1] == real[i]:
                        a3 = i + 1
                        i += 1
                    else:
                        break
            a3 = min(a3, len(real) - 1) if len(real) else 0
            if a3 > a2:
                touched_ext += 1
                ext_gain_by[F.get(pos + k, (None, None))[0]] += a3 - a2
            ext_tok += a3 + 1
            ext_us += x["us"] if w == k else us_of(1 + w)
            pos += len(t)
    base_tps = base_tok / base_us * 1e6
    print(f"traces: {', '.join(os.path.basename(p) for p in paths)}  heuristic={'on' if heuristic else 'off'}")
    print(f"requests {len(allreqs)}, rounds {nrounds}, committed tokens {base_tok:.0f}, tokens/round "
          f"{base_tok / nrounds:.3f}, {base_tps:.1f} tok/s (round times); unparsed positions {bad}")
    print("round us by width: " + ", ".join(f"T{w}={mean_us[w]:.0f}(n{len(width_us[w])})" for w in sorted(mean_us)))
    print("\nforced-token predictions over ALL output positions (precision = realized token == forced token):")
    print("state      fired   correct  precision")
    for st in sorted(prec, key=lambda s: -prec[s]):
        print(f"{str(st):10s} {prec[st]:6d} {prec_ok[st]:8d} {prec_ok[st] / prec[st]:9.3f}")
    print(f"total      {sum(prec.values()):6d} {sum(prec_ok.values()):8d}   (of {sum(len(r['rounds']) and sum(len(x['t']) for x in r['rounds']) for r in allreqs)} output tokens)")
    print(f"\nsubst (same widths): rounds changed {touched} ({100 * touched / nrounds:.1f}%), tokens/round "
          f"{base_tok / nrounds:.3f} -> {sub_tok / nrounds:.3f} ({sub_tok / base_tok - 1:+.2%}); "
          f"tok/s {sub_tok / base_us * 1e6 / base_tps - 1:+.2%}")
    print("  gain by state of the first changed position: " + ", ".join(f"{k}:+{v}" for k, v in gain_by.most_common()))
    print("  loss by state: " + (", ".join(f"{k}:-{v}" for k, v in loss_by.most_common()) or "none"))
    print(f"extend (+ forced tail, width cap 8): rounds extended {touched_ext} ({100 * touched_ext / nrounds:.1f}%), "
          f"tokens/round {ext_tok / nrounds:.3f} ({ext_tok / base_tok - 1:+.2%}); tok/s "
          f"{ext_tok / ext_us * 1e6 / base_tps - 1:+.2%} (ESTIMATE, per-width round times)")
    print("  extend gain by state: " + ", ".join(f"{k}:+{v}" for k, v in ext_gain_by.most_common()))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--selftest" in sys.argv:
        for s in ["\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n",
                  "\n<function=grep>\n<parameter=pattern>\nfoo\n</parameter>\n"]:
            print(repr(s), [tbytes(t) for t in tokenize(s)])
        sys.exit()
    analyse(args, "--heuristic" in sys.argv)
