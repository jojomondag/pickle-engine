#!/usr/bin/env python3
"""Parse 'spec stats | T=w n=N Xus acc a0 a1 ... a(w-1)' lines from a qwengine-serve log.
Note acc array lists counts for accepted = 0..w-1 drafts. Print per-group histograms.
usage: hist.py <log> <group spec>   group spec: name:first:count,name:first:count ... (request indices)"""
import re, sys
from collections import defaultdict

lines = [l for l in open(sys.argv[1], errors="replace") if "spec stats" in l]
reqs = []
for l in lines:
    per = {}
    for m in re.finditer(r"T=(\d+) n=(\d+) (\d+)us acc((?: \d+)+)", l):
        w, n, us = int(m.group(1)), int(m.group(2)), int(m.group(3))
        acc = [int(x) for x in m.group(4).split()]
        per[w] = (n, us, acc)
    reqs.append(per)
print(f"{len(reqs)} requests with spec stats")
groups = []
if len(sys.argv) > 2:
    for g in sys.argv[2].split(","):
        name, a, c = g.split(":")
        groups.append((name, int(a), int(c)))
else:
    groups = [("all", 0, len(reqs))]
for name, a, c in groups:
    tot = defaultdict(lambda: [0, 0.0, None])
    for per in reqs[a:a + c]:
        for w, (n, us, acc) in per.items():
            t = tot[w]
            t[0] += n; t[1] += n * us
            t[2] = acc if t[2] is None else [x + y for x, y in zip(t[2], acc)]
    rounds = sum(t[0] for t in tot.values())
    print(f"== {name} (requests {a}..{a + c - 1}): {rounds} rounds")
    for w in sorted(tot):
        n, sus, acc = tot[w]
        hist = " ".join(str(x) for x in acc)
        top = acc[w - 1] if len(acc) >= w else 0
        accn = sum(acc)  # rounds counted in acc (accepted < w)
        mean_acc = sum(i * x for i, x in enumerate(acc)) / accn if accn else 0
        print(f"  T={w}: rounds {n} ({100 * n / rounds:.1f}%), step {sus / n:.0f} us, acc hist[0..{w - 1}] {hist}"
              f" | ceiling bin (all {w - 1} drafts) {top} = {100 * top / max(accn, 1):.1f}% | mean acc {mean_acc:.2f}")
