#!/usr/bin/env python3
"""Compare a workload's round trace (tools/round_class.py --json) with the REAL-turn reference.

  tools/round_compare.py SYNTH.json [--ref results/real-round-trace/final-real-nothink.json] [--title-ref REAL]

Prints, per first-rejection class, the share of rounds and the conditional acceptance side by side, the
difference in percentage points, and tokens per round; flags classes off by more than 5 pp and tokens per
round off by more than 5 %. Uses the last entry of each file (the pooled one when --pool was given).
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["none", "arg", "copy", "xml", "think", "eot", "name", "prose"]


def last(path, title=None):
    d = json.load(open(path))
    if title:
        d = [x for x in d if title in x["title"]] or d
    return d[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("synth")
    ap.add_argument("--ref", default=os.path.join(HERE, "..", "results", "real-round-trace", "final-real-nothink.json"))
    ap.add_argument("--title-ref", default="REAL")
    a = ap.parse_args()
    s, r = last(a.synth), last(a.ref, a.title_ref)
    print(f"{'class':8s} {'real %rounds':>12s} {'synth':>7s} {'diff pp':>8s}   {'real acc':>8s} {'synth':>6s}")
    worst = 0.0
    for c in CLASSES:
        rc, sc = r["classes"].get(c, {}), s["classes"].get(c, {})
        rp, sp = rc.get("pct_rounds", 0.0), sc.get("pct_rounds", 0.0)
        if not rp and not sp:
            continue
        d = sp - rp
        worst = max(worst, abs(d))
        ra, sa = rc.get("cond_acc"), sc.get("cond_acc")
        print(f"{c:8s} {rp:12.1f} {sp:7.1f} {d:+8.1f}{' !' if abs(d) > 5 else '  '} {ra if ra is not None else '-':>8} "
              f"{sa if sa is not None else '-':>6}")
    tr, ts = r["tok_per_round"], s["tok_per_round"]
    print(f"tokens/round real {tr:.3f} synth {ts:.3f} ({100 * (ts / tr - 1):+.1f} %){' !' if abs(ts / tr - 1) > 0.05 else ''}")
    print(f"worst class gap {worst:.1f} pp -> {'MATCH' if worst <= 5 and abs(ts / tr - 1) <= 0.05 else 'NO MATCH'}")


if __name__ == "__main__":
    main()
