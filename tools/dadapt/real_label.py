#!/usr/bin/env python3
"""Join a parsed PICKLE_DADAPT_DUMP (.npz from parse.py) of a bench/real_round_trace.py replay with its
PICKLE_ROUND_TRACE file, and label every slot with tools/round_class.py's token class and its session.
usage: real_label.py <parsed.npz> <trace.jsonl> <replay-outdir> <out.npz>
Adds per slot: cls (class index into CLASSES of the TRUE token y), sess (session index, -1 = warmup),
tin (turn index within the session); per VRF2 round: r_sess, r_tin, r_cls (class of the true token at
the first rejected position, 'none' / 'nodraft' as round_class.py) and r_src from the trace (M/N/L/S/C).
PRIVATE: the output is derived per token from the user's turns. Keep it in ~/scratch."""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import round_class as rc  # noqa: E402

CLS = rc.ROUND_CLASSES   # xml name copy arg prose think think_end eot none nodraft

npz, trace, outdir, out = sys.argv[1:5]
d = dict(np.load(npz))
# replay order: sorted(glob(session*.jsonl)) (lexicographic), lines in order; the warmup request first
files = sorted(glob.glob(os.path.join(outdir, "session*.jsonl")))
order = []
for f in files:
    si = int(os.path.basename(f)[7:-6])
    n = sum(1 for _ in open(f))
    order += [(si, i) for i in range(n)]
reqs, cur = [], None
for line in open(trace):
    r = json.loads(line)
    if "ctx" in r:
        cur = {"ctx": r["ctx"], "rounds": []}; reqs.append(cur)
    elif "end" in r:
        cur = None
    elif cur is not None:
        cur["rounds"].append(r)
print(f"trace requests {len(reqs)} (incl. warmup), replay turns {len(order)}")
nturn = int(d["turn"].max()) + 1 if len(d["turn"]) else 0
r_turn = d.get("r_turn")
nturn = max(nturn, int(r_turn.max()) + 1 if r_turn is not None else 0)
off = len(reqs) - len(order)          # warmup requests before the replay
if off < 0:
    raise SystemExit("fewer trace requests than replay turns")
labels = {}                           # dump turn -> (start, cls list)
mism = 0
for t in range(len(reqs)):
    rq = reqs[t]
    ctx = rq["ctx"]
    gen = [x for r in rq["rounds"] for x in r["t"]]
    base = rc.label_generated(ctx, gen)
    start = len(ctx)
    seq = list(ctx) + gen
    prompt4 = {tuple(ctx[q:q + 4]) for q in range(len(ctx) - 3)}

    def in_prompt_span(p):
        return any(q + 4 <= len(seq) and tuple(seq[q:q + 4]) in prompt4 for q in range(max(0, p - 3), p + 1))
    cls = []
    for j, b in enumerate(base):
        p = start + j
        cls.append(("copy" if in_prompt_span(p) else ("arg" if b == "val" else "prose")) if b in ("val", "prose") else b)
    labels[t] = (start, cls, seq, rq["rounds"])
# alignment check: the dump's emitted token at a position equals the trace's token there
ys, yt, yp = d["y"], d["turn"], d["F"] + 1 + d["slot"]
chk = 0
for i in range(0, len(ys), max(1, len(ys) // 5000)):
    t = int(yt[i])
    if t not in labels:
        mism += 1; continue
    s, c, seq, _ = labels[t]
    chk += 1
    if not (0 <= yp[i] < len(seq)) or seq[yp[i]] != ys[i]:
        mism += 1
print(f"alignment: checked {chk} slots, mismatched {mism}")
if mism > 0.01 * max(chk, 1):
    raise SystemExit("dump and trace do not align")


def cls_at(t, p):
    s, c, _, _ = labels[t]
    return CLS.index(c[p - s]) if 0 <= p - s < len(c) else CLS.index("eot")


def sess_of(t):
    return order[t - off] if t - off >= 0 and t - off < len(order) else (-1, -1)


d["cls"] = np.array([cls_at(int(t), int(p)) for t, p in zip(yt, yp)], np.int8)
d["sess"] = np.array([sess_of(int(t))[0] for t in yt], np.int16)
d["tin"] = np.array([sess_of(int(t))[1] for t in yt], np.int16)
# per trace round (the auto policy's real rounds): source, width, accepted, first-rejection class
R = {k: [] for k in ["q_turn", "q_p0", "q_k", "q_a", "q_n", "q_src", "q_cls", "q_sess", "q_tin", "q_us"]}
for t, (s, c, seq, rounds) in labels.items():
    pos = s
    for r in rounds:
        k, a, n = r["k"], r["a"], len(r["t"])
        if k == 0:
            q = "nodraft"
        elif a >= k:
            q = "none"
        else:
            q = c[pos + a - s] if 0 <= pos + a - s < len(c) else "eot"
        # the round's anchor is the token before pos (the last committed token): VRF2 p0 = pos - 1
        R["q_turn"].append(t); R["q_p0"].append(pos - 1); R["q_k"].append(k); R["q_a"].append(a); R["q_n"].append(n)
        R["q_src"].append(r["s"]); R["q_cls"].append(CLS.index(q)); R["q_us"].append(r["us"])
        se = sess_of(t); R["q_sess"].append(se[0]); R["q_tin"].append(se[1])
        pos += n
for k, v in R.items():
    d[k] = np.array(v)
np.savez(out, **d)
src = np.array(R["q_src"]); real = np.array(R["q_sess"]) >= 0
toks = np.array(R["q_n"])[real]
print(f"rounds (replay only) {real.sum()}, tokens {toks.sum()}, tok/round {toks.mean():.3f}, "
      f"lookup share {(src[real] == 'L').mean():.3f}, sources " +
      " ".join(f"{s}:{(src[real] == s).mean():.3f}" for s in sorted(set(src[real]))))
print("slot class mix (replay):", " ".join(f"{CLS[i]}:{(d['cls'][d['sess'] >= 0] == i).mean():.3f}" for i in range(len(CLS))))
