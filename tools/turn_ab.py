#!/usr/bin/env python3
"""real_agent2 A/B summary over bench.py result files: per run the median turn wall over all 96 scored turns,
median fixed_ms, and whether tokens / drafts / accepted counts match the first run turn by turn.
  tools/turn_ab.py A1.json A2.json ... -- B1.json B2.json ...
"""
import json, statistics, sys


def turns(f):
    d = json.load(open(f))
    d = d.get("pickle", d)
    out = []
    for pre in ("real_agent2", "real_agent2_nothink"):
        for k in range(3):
            out += d[f"{pre}_s{k}_turns"][1:]
    return out


args = sys.argv[1:]
i = args.index("--")
sides = {"A": args[:i], "B": args[i + 1:]}
ref = None
meds = {}
for side, files in sides.items():
    meds[side] = []
    for f in files:
        t = turns(f)
        key = [(r["tokens"], r["draft_n"], r["draft_acc"], r["prompt_tokens"]) for r in t]
        ref = ref or key
        w = statistics.median(r["wall"] for r in t) * 1000
        fx = statistics.median(r["fixed_ms"] for r in t)
        meds[side].append(w)
        print(f"{side} {f}: wall med {w:.2f} ms, mean {statistics.fmean(r['wall'] for r in t) * 1000:.2f} ms, "
              f"fixed med {fx:.2f} ms, prompt_ms med {statistics.median(r['prompt_ms'] for r in t):.2f}, "
              f"predicted_ms med {statistics.median(r['predicted_ms'] for r in t):.2f}, "
              f"token path same as first run {sum(a == b for a, b in zip(key, ref))}/{len(key)}")
a, b = statistics.fmean(meds["A"]), statistics.fmean(meds["B"])
print(f"mean of run medians: A {a:.2f} ms, B {b:.2f} ms, B/A {b / a:.4f} ({(b - a):+.2f} ms)")
