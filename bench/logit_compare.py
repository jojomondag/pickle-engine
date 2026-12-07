#!/usr/bin/env python3
"""Compare two logit dumps of `qwengine-profile --logit-dump` (FP32 rows of 248320 logits).

usage: logit_compare.py A.bin B.bin [--chunks 8,16,24,...]

Per delta chunk (--chunks = the --delta-sweep list of the dump) and overall: positions,
bit-identical rows, argmax agreement, max |diff|, mean |diff|, and the mean KL(A||B) of the
softmax. Also compares A.bin.state / B.bin.state (recurrent state bytes after the deltas) if
present: bytes differing and the max |diff| as BF16/FP32 is not attempted (raw byte count only).
"""
import argparse, os, sys
import numpy as np

V = 248320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--chunks", default="")
    a = ap.parse_args()
    A = np.memmap(a.a, dtype=np.float32, mode="r").reshape(-1, V)
    B = np.memmap(a.b, dtype=np.float32, mode="r").reshape(-1, V)
    n = min(len(A), len(B))
    chunks = [int(x) for x in a.chunks.split(",") if x] or [n]
    rows = []
    for i in range(n):
        x = np.asarray(A[i], dtype=np.float64)
        y = np.asarray(B[i], dtype=np.float64)
        same = bool(np.array_equal(A[i], B[i]))
        d = np.abs(x - y)
        px = np.exp(x - x.max()); px /= px.sum()
        ly = y - y.max(); ly -= np.log(np.exp(ly).sum())
        lx = np.log(np.maximum(px, 1e-300))
        kl = float((px * (lx - ly)).sum())
        rows.append((same, int(x.argmax()) == int(y.argmax()), float(d.max()), float(d.mean()), kl))
    o = 0
    print(f"{'chunk':>6s} {'rows':>5s} {'bitsame':>7s} {'argmax':>7s} {'max|d|':>9s} {'mean|d|':>9s} {'meanKL':>10s}")
    def show(name, rs):
        if not rs:
            return
        print(f"{name:>6s} {len(rs):5d} {sum(r[0] for r in rs):7d} {sum(r[1] for r in rs):7d} "
              f"{max(r[2] for r in rs):9.4f} {np.mean([r[3] for r in rs]):9.5f} {np.mean([r[4] for r in rs]):10.2e}")
    for c in chunks:
        show(str(c), rows[o:o + c])
        o += c
    show("all", rows)
    sa, sb = a.a + ".state", a.b + ".state"
    if os.path.exists(sa) and os.path.exists(sb):
        x = np.fromfile(sa, dtype=np.uint8)
        y = np.fromfile(sb, dtype=np.uint8)
        print(f"state bytes {len(x)}: differing {int((x != y).sum())} ({(x != y).mean() * 100:.2f} %)")


if __name__ == "__main__":
    main()
