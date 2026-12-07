#!/usr/bin/env python3
"""Compare greedy runs of bench/greedy-width.py made with --probe (sup-greedy-width).

  bench/greedy-width-report.py results/gw-<tag>.json [--ref k0]

For every config against the reference: per prompt the first position where the chosen tokens differ,
the width of the pass that produced it on each side, both sides' full-head top-2 margin there, and over
the positions before it (same context on both sides) the logit difference of the top-1 token between
the two runs (how large the width numerics are). Also the margin distribution at all positions.
"""
import argparse, json, os, re, statistics, struct, sys

LINE = re.compile(r"gprobe p=(\d+) T=(\d+) j=(\d+) c=(\d+) a=(\d+) (\S+) b=(\d+) (\S+) x=([0-9a-f]+)(?: m=([0-9a-f]+))?")


def parse(log):
    reqs, cur = [], None
    for ln in open(log, errors="replace"):
        if "gprobe begin" in ln:
            cur = {}
            reqs.append(cur)
            continue
        m = LINE.search(ln)
        if m and cur is not None:
            p, T, j, c, a, va, b, vb, x, mh = m.groups()
            v1 = struct.unpack("<f", struct.pack("<I", int(x, 16)))[0]   # exact top-1 logit
            cur[int(p)] = (int(T), int(c), int(a), v1, int(b), float(vb), x, mh)
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--json", default=None, help="write the per-prompt table here")
    args = ap.parse_args()
    d = json.load(open(args.result))
    base = args.result[:-5]
    names = list(d["configs"])
    ref = args.ref or names[0]
    logs = {n: parse(f"{base}.{n}.server.log") for n in names}
    prompts = d["prompts"]
    # the startup warmup is the first "gprobe begin" of every log: drop leading extras
    for n in names:
        extra = len(logs[n]) - len(prompts)
        if extra > 0:
            logs[n] = logs[n][extra:]
    all_margins = [r[3] - r[5] for req in logs[ref] for r in req.values()]
    all_margins.sort()
    q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))] if xs else float("nan")
    print(f"ref {ref}: {len(all_margins)} positions, top-2 margin p1 {q(all_margins, .01):.3f} p5 {q(all_margins, .05):.3f} "
          f"p50 {q(all_margins, .5):.3f}; share < 0.05: {sum(m < .05 for m in all_margins) / max(1, len(all_margins)):.4f}, "
          f"< 0.1: {sum(m < .1 for m in all_margins) / max(1, len(all_margins)):.4f}, "
          f"< 0.25: {sum(m < .25 for m in all_margins) / max(1, len(all_margins)):.4f}")
    table = []
    for n in names:
        if n == ref:
            continue
        ndiff = 0
        dv_all = []
        bitsame = 0
        mixsame = 0
        npos = 0
        for i, pr in enumerate(prompts):
            A, B = logs[ref][i], logs[n][i]
            same_text = d["configs"][n]["rows"][pr]["sha"] == d["configs"][ref]["rows"][pr]["sha"]
            ps = sorted(set(A) & set(B))
            first = None
            dvs = []
            for p in ps:
                ra, rb = A[p], B[p]
                if ra[1] != rb[1]:
                    first = p
                    break
                if ra[2] == rb[2]:
                    dvs.append(abs(ra[3] - rb[3]))  # exact (bits) top-1 logit difference
                    bitsame += ra[6] == rb[6]
                    mixsame += ra[7] is not None and ra[7] == rb[7]
                    npos += 1
            dv_all += dvs
            row = {"cfg": n, "prompt": pr, "same_text": same_text,
                   "dv_max": max(dvs) if dvs else 0, "dv_med": statistics.median(dvs) if dvs else 0}
            if first is not None:
                ndiff += 1
                ra, rb = A[first], B[first]
                row.update(pos=first - min(A), T_ref=ra[0], T_cfg=rb[0], tok_ref=ra[1], tok_cfg=rb[1],
                           margin_ref=round(ra[3] - ra[5], 4), margin_cfg=round(rb[3] - rb[5], 4),
                           top_ref=(ra[2], ra[3], ra[4], ra[5]), top_cfg=(rb[2], rb[3], rb[4], rb[5]),
                           chosen_is_head_top1=(ra[1] == ra[2], rb[1] == rb[2]))
                print(f"  {n:8s} {pr:9s} DIFF at gen {row['pos']:4d}: ref T={ra[0]} tok {ra[1]} margin {row['margin_ref']:.4f} "
                      f"({ra[2]}:{ra[3]:.4f} {ra[4]}:{ra[5]:.4f}) | {n} T={rb[0]} tok {rb[1]} margin {row['margin_cfg']:.4f} "
                      f"({rb[2]}:{rb[3]:.4f} {rb[4]}:{rb[5]:.4f}) | before: |dlogit| max {row['dv_max']:.2e} med {row['dv_med']:.2e}")
            elif not same_text:
                print(f"  {n:8s} {pr:9s} text differs but probed tokens agree (length/stop?)")
            table.append(row)
        dv_all.sort()
        print(f"{n} vs {ref}: {ndiff}/{len(prompts)} prompts diverge; on shared-context positions top-1 logit "
              f"|diff| p50 {q(dv_all, .5):.2e} p99 {q(dv_all, .99):.2e} max {dv_all[-1] if dv_all else 0:.2e}; "
              f"bit-identical top-1 logit {bitsame}/{npos}, final hidden (hash) {mixsame}/{npos}")
    if args.json:
        json.dump(table, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
