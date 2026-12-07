#!/usr/bin/env python3
"""Screen-miss analysis of greedy-width.py --probe logs (sup-greedy-width follow-up).

  bench/greedy-screen-report.py results/gw-<tag>.<cfg>.server.log [...] [--delta 4,6,8]

Per generated position: chosen token c (screened head), full FP8 head top t. Misses (c != t) are split
into screening misses (t not in the candidate set) and precision misses (t in the set). For the exact
fallback rule "rescore when winner - bound < delta" it prints the proxy error er = max(full - proxy)
over tokens within 4 logits of the top, the gap G = top - bound, and the fire rate per delta."""
import argparse, re
LINE = re.compile(r"gprobe p=(\d+) T=(\d+) j=(\d+) c=(\d+) a=(\d+) (\S+) b=(\d+) (\S+) x=\S+ m=\S+ "
                  r"in=(\d) rc=(\d+) rg=(\d+) pt=(\S+) bd=(\S+) er=(\S+) f=(\d)")
ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="+")
ap.add_argument("--delta", default="2,3,4,5,6,8,10")
a = ap.parse_args()
rows = []
for f in a.logs:
    first = True
    for ln in open(f, errors="replace"):
        m = LINE.search(ln)
        if m:
            p, T, j, c, t, vt, b, vb, inn, rc, rg, pt, bd, er, fi = m.groups()
            rows.append(dict(c=int(c), t=int(t), vt=float(vt), b=int(b), vb=float(vb), inn=int(inn), rc=int(rc),
                             rg=int(rg), pt=float(pt), bd=float(bd), er=float(er), f=int(fi), T=int(T)))
rows = [r for r in rows if r["T"] > 0]   # T=0: first token (full head + sample, not screened)
n = len(rows)
miss = [r for r in rows if r["c"] != r["t"]]
scr = [r for r in miss if not r["inn"]]
pre = [r for r in miss if r["inn"]]
print(f"positions {n}; misses {len(miss)} ({100 * len(miss) / max(1, n):.3f} %): screening {len(scr)}, precision {len(pre)}")
for r in sorted(miss, key=lambda r: r["vt"] - r["vb"]):
    marg = r["vt"] - r["vb"]
    print(f"  miss: chose {r['c']} true {r['t']} margin {'%.3f' % marg if r['c'] == r['b'] else '>=%.3f' % marg} "
          f"in_set {r['inn']} rank_in_cta {r['rc']} rank_global {r['rg']} proxy_t {r['pt']:.2f} bound {r['bd']:.2f} "
          f"true-bound {r['vt'] - r['bd']:.2f} err {r['er']:.2f}")
ers = sorted(r["er"] for r in rows)
q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
print(f"proxy error er (full - proxy, tokens within 4 of top): p50 {q(ers, .5):.2f} p99 {q(ers, .99):.2f} "
      f"p99.9 {q(ers, .999):.2f} max {ers[-1]:.2f}")
G = sorted(r["vt"] - r["bd"] for r in rows)
print(f"gap top - bound: p1 {q(G, .01):.2f} p5 {q(G, .05):.2f} p50 {q(G, .5):.2f}; misses' true-bound max "
      f"{max([r['vt'] - r['bd'] for r in miss], default=float('nan')):.2f}")
for d in [float(x) for x in a.delta.split(",")]:
    fire = sum(1 for r in rows if r["vt"] - r["bd"] < d)
    caught = sum(1 for r in miss if r["vt"] - r["bd"] < d)   # c's score <= vt, so this is a lower bound
    print(f"delta {d:5.1f}: fires at {fire}/{n} = {100 * fire / n:.2f} % of positions; misses caught >= {caught}/{len(miss)}")
