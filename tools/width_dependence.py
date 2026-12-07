#!/usr/bin/env python3
"""How much the verify width depends on the drawn drafts' own confidence (sup-sampling-exact).

  tools/width_dependence.py SERVER.log [--max-k 7]

Reads PICKLE_TRACE_STEPS lines ("steptrace R k=K acc=A d=... l=... c=<next round's confidences>").
The confidences printed on round R are the ones round R+1 decides its width from, so rounds 1.. of a
request are paired with the previous line's c=. For every slot i it prints v = P(slot i verified)
and, binned by that slot's confidence conf_i = q_i(d_i), the mean absolute deviation
sum_b w_b |v_b - v|. Speculative sampling at slot i is off by at most E_d |v(d) - v| in total
variation (see PROGRESS.md), so this is an estimate of that bound, pooled over contexts (it
counts state-to-state variation that merely correlates with conf_i too, so it overstates).
"""
import struct
import sys


def f32(h):
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def main():
    path = sys.argv[1]
    rows = []  # (conf vector used for the decision, k)
    prev_r, prev_c = None, None
    for line in open(path, errors="replace"):
        i = line.find("steptrace ")
        if i < 0:
            continue
        parts = line[i:].split()
        if parts[1] == "first":
            continue
        r = int(parts[1])
        k = int(parts[2][2:])
        c = [f32(h) for h in parts[-1][2:].split(",") if h]
        if r > 0 and prev_r == r - 1 and prev_c:
            rows.append((prev_c, k))
        prev_r, prev_c = r, c
    print(f"rounds {len(rows)}")
    hist = [0] * 8
    for _, k in rows:
        hist[min(k, 7)] += 1
    print("width histogram k=0..7:", hist)
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01]
    for s in range(7):
        pts = [(c[s], k > s) for c, k in rows if len(c) > s]
        if not pts:
            continue
        v = sum(x for _, x in pts) / len(pts)
        mad, cells = 0.0, []
        for lo, hi in zip(edges, edges[1:]):
            b = [x for cf, x in pts if lo <= cf < hi]
            if not b:
                continue
            vb = sum(b) / len(b)
            mad += len(b) / len(pts) * abs(vb - v)
            cells.append(f"[{lo:.2f},{hi:.2f}) n={len(b)} v={vb:.3f}")
        print(f"slot {s}: P(verified)={v:.3f}  MAD over conf bins={mad:.4f}")
        print("   " + "; ".join(cells))


if __name__ == "__main__":
    main()
