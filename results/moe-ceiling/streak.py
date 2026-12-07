#!/usr/bin/env python3
"""From 'spec trace' lines (3 chars per round: k, accepted, L/space) estimate what a wider verify
row would buy. usage: streak.py <log> [first:count]   (request indices among spec-trace lines)
Model (ESTIMATED): past draft 7 the per-position acceptance continues geometrically with p = the
observed conditional acceptance of positions 5..7 at T=8; step cost past T=8 extrapolated linearly
with the measured T=4..8 slope. Two policies: always T=W when the round would be T=8, and widen
only when the PREVIOUS round hit the T=8 ceiling."""
import re, sys
lines = [l.rstrip("\n").split("spec trace ", 1)[1] for l in open(sys.argv[1], errors="replace") if "spec trace " in l]
a, c = (map(int, sys.argv[2].split(":")) if len(sys.argv) > 2 else (0, len(lines)))
rounds = []
for s in lines[a:a + c]:
    rr = [(int(s[i]), int(s[i + 1]), s[i + 2] == "L") for i in range(0, len(s) - 1, 3)]
    rounds.append(rr)
flat = [r for rr in rounds for r in rr]
t8 = [r for r in flat if r[0] == 7]
n8 = len(t8)
ceil = sum(1 for r in t8 if r[1] == 7)
ge = lambda k: sum(1 for r in t8 if r[1] >= k)
p = (ge(5) and ge(6) / ge(5) + ge(7) / ge(6)) / 2 if ge(6) else 0
p567 = [round(ge(k) / ge(k - 1), 3) if ge(k - 1) else 0 for k in (5, 6, 7)]
# conditional: P(ceiling | previous round was a T=8 ceiling), within a request
pc = pn = 0
for rr in rounds:
    for x, y in zip(rr, rr[1:]):
        if x[0] == 7 and x[1] == 7:
            pn += 1
            if y[0] == 7 and y[1] == 7: pc += 1
print(f"requests {len(rounds)}, rounds {len(flat)}, T=8 rounds {n8}, ceiling {ceil} ({100 * ceil / max(n8, 1):.1f}%), "
      f"cond. acceptance pos5..7 {p567}, p used {p:.3f}; P(ceil | prev ceil) {pc}/{pn} = {pc / max(pn, 1):.2f}")
if len(sys.argv) > 3:
    t4, t8us = map(float, sys.argv[3].split(","))   # measured step us at T=4 and T=8
    slope = (t8us - t4) / 4
    tok8 = sum(r[1] + 1 for r in t8)
    for W in (12, 16):
        extra_per_ceil = sum(p ** j for j in range(1, W - 8 + 1))
        cost = t8us + slope * (W - 8)
        # always wide: every T=8 round becomes T=W
        base = tok8 / (n8 * t8us)
        wide = (tok8 + ceil * extra_per_ceil) / (n8 * cost)
        # conditional: widen only rounds after a ceiling round, with P(ceil|prev ceil)
        pcc = pc / max(pn, 1)
        nw = pn
        cond = (tok8 + nw * pcc * extra_per_ceil) / (n8 * t8us + nw * slope * (W - 8))
        print(f"  W={W}: est step {cost:.0f} us; T=8 rounds tok/ms {base * 1e3:.3f} -> always-wide {wide * 1e3:.3f} "
              f"({100 * (wide / base - 1):+.1f}%), widen-after-ceiling {cond * 1e3:.3f} ({100 * (cond / base - 1):+.1f}%)")
