#!/usr/bin/env python3
"""Drafter calibration under sampling, offline, from PICKLE_COUPLE_TRACE dumps + their .idx.json
(tools/draftcal_trace_run.py).

The DFlash selector drafts x_i ~ q_i = softmax(s_i / T) over its 16 candidates (T = request temperature;
s_i depends on x_{i-1} through the selector, not on later positions). A calibrated drafter uses
q'_i = softmax(s_i / t_i) = normalise(q_i ** (T / t_i)) instead. Acceptance stays standard speculative
sampling with the q' the draft was drawn from, so E[tokens/round] under q' is, EXACTLY and unbiased, by
importance weighting along the recorded path (p_j(x_j) is the target's filtered probability of the drafted
token given anchor + x_<j, which the trace holds for every drafted prefix):
    E_q'[tok] = 1 + sum_i E_q[ prod_{j<=i} min(q'_j(x_j), p_j(x_j)) / q_j(x_j) ]
(at q' = q this is the token-wise path estimate of tools/couple_sim.py). The round's width k is the
recorded one (the controller could pick other widths under q'; not modelled). Rounds without a stored q
(plain T=1 decode, non-DFlash drafts) count with their realised tokens on both sides.

Calibrations (fit on the train half of seeds, evaluated on the held-out half):
  stock : t = T
  (a)   : one global t
  (b)   : per-position t_i, i = 1..7
  (c)   : t_i * c_b, b = bucket of the stock top-1 probability max_c q_i(c) (known before the draw)
usage: draftcal_fit.py trace.bin [trace2.bin ...] [--boot 2000]"""
import argparse, json, struct, sys
import numpy as np

CAP = 20
QREC = 176
KMAX = 7
T_REQ = 0.7
BUCKETS = np.array([0.0, 0.35, 0.6, 0.8, 0.93, 1.01])   # stock top-1 q edges


def parse(path):
    b = open(path, "rb").read()
    idx = json.load(open(path + ".idx.json"))
    starts = np.array([m["start"] for m in idx]); ends = np.array([m["end"] for m in idx])
    off, recs = 0, []
    while off < len(b):
        o0 = off
        magic, T, anchor, pos, kind, acc, cnt = struct.unpack_from("<7i", b, off); off += 28
        assert magic == 0x314C5043, (path, off)
        kk = T - 1
        drafts = np.frombuffer(b, np.int32, max(kk, 0), off); off += 4 * max(kk, 0)
        off += 4 * cnt
        r = dict(T=T, kind=kind, acc=acc)
        if T >= 2:
            q = []
            for i in range(kk):
                n = struct.unpack_from("<i", b, off)[0]
                ids = np.frombuffer(b, np.int32, CAP, off + 4)
                pr = np.frombuffer(b, np.float32, CAP, off + 4 + 4 * CAP)
                q.append((ids[:n], pr[:n]))
                off += QREC
            sup = np.frombuffer(b, np.int32, T, off); off += 4 * T
            pidx = np.frombuffer(b, np.int32, T * CAP, off).reshape(T, CAP); off += 4 * T * CAP
            ppr = np.frombuffer(b, np.float32, T * CAP, off).reshape(T, CAP); off += 4 * T * CAP
            ok = kind == 1 and all(len(qi[0]) == 16 for qi in q)
            if ok:
                L = np.zeros((KMAX, 16)); D = np.zeros(KMAX, np.int64); P = np.zeros(KMAX)
                for i in range(kk):
                    ids, pr = q[i]; d = int(drafts[i])
                    w = np.nonzero(ids == d)[0]
                    if len(w) == 0 or pr[w[0]] <= 0:
                        ok = False; break
                    L[i] = np.log(np.maximum(pr.astype(np.float64), 1e-30)); D[i] = w[0]
                    pm = np.nonzero(pidx[i, :sup[i]] == d)[0]
                    P[i] = float(ppr[i, pm[0]]) if len(pm) else 0.0
                if ok:
                    r.update(L=L, D=D, P=P, k=kk)
        j = int(np.searchsorted(ends, o0, side="right"))
        meta = idx[j] if j < len(idx) and starts[j] <= o0 < ends[j] else {"workload": "?"}
        r["wl"] = meta["workload"]; r["seed"] = meta.get("seed", -1)
        recs.append(r)
    return recs


class Data:
    def __init__(self, recs):
        spec = [r for r in recs if "L" in r]
        fixed = [r for r in recs if "L" not in r]
        self.R = len(spec)
        self.L = np.stack([r["L"] for r in spec]) if spec else np.zeros((0, KMAX, 16))
        self.D = np.stack([r["D"] for r in spec]) if spec else np.zeros((0, KMAX), np.int64)
        self.P = np.stack([r["P"] for r in spec]) if spec else np.zeros((0, KMAX))
        self.K = np.array([r["k"] for r in spec])
        self.mask = np.arange(KMAX)[None, :] < self.K[:, None]
        self.real_acc = np.array([r["acc"] for r in spec])
        self.fixed_tok = np.array([r["acc"] + 1 for r in fixed], float)
        lq = self.L
        self.lqd = np.take_along_axis(lq, self.D[:, :, None], 2)[:, :, 0]
        self.top = np.exp(lq.max(2))
        self.bucket = np.clip(np.searchsorted(BUCKETS, self.top, side="right") - 1, 0, len(BUCKETS) - 2)
        self.posidx = np.broadcast_to(np.arange(KMAX)[None, :], self.lqd.shape)

    def tok_rounds(self, tau):
        """per spec-round expected tokens under per-(round,pos) draft temperature tau [R,KMAX]."""
        ratio = T_REQ / tau
        z = self.L * ratio[:, :, None]
        z -= z.max(2, keepdims=True)
        lqp = (self.lqd * ratio - self.L.max(2) * ratio) - np.log(np.exp(z).sum(2))
        qp = np.exp(lqp)
        w = np.minimum(qp, self.P) / np.exp(self.lqd)
        w = np.where(self.mask, w, 0.0)
        return 1.0 + np.cumprod(w, 1).sum(1)

    def tau_of(self, params, kind):
        if kind == "stock":
            return np.full(self.lqd.shape, T_REQ)
        if kind == "a":
            return np.full(self.lqd.shape, params[0])
        tp = np.asarray(params[:KMAX])[self.posidx]
        if kind == "b":
            return tp
        cb = np.asarray(params[KMAX:])[self.bucket]
        return tp * cb

    def mean_tok(self, params, kind, include_fixed=True):
        t = self.tok_rounds(self.tau_of(params, kind))
        if include_fixed:
            return (t.sum() + self.fixed_tok.sum()) / (len(t) + len(self.fixed_tok))
        return t.mean()


def fit(d, kind):
    grid = np.round(np.concatenate([[0.01, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175], np.arange(0.20, 1.41, 0.05)]), 3)
    if kind == "a":
        best = max(grid, key=lambda t: d.mean_tok([t], "a", False))
        return [float(best)]
    nb = len(BUCKETS) - 1
    params = [T_REQ] * KMAX + ([1.0] * nb if kind == "c" else [])
    a = fit(d, "a")[0]
    params[:KMAX] = [a] * KMAX
    cgrid = np.round(np.arange(0.5, 2.01, 0.05), 3)
    for _ in range(4):
        for i in range(len(params)):
            g = grid if i < KMAX else cgrid
            vals = []
            for v in g:
                pp = list(params); pp[i] = float(v)
                vals.append(d.mean_tok(pp, kind, False))
            params[i] = float(g[int(np.argmax(vals))])
        if kind == "c":   # fix the scale ambiguity: geometric mean of c_b over used buckets = 1
            pass
    return params


def boot_ratio(d_test, groups, kinds_params, B, rng):
    """paired cluster bootstrap over requests (or sessions) of mean tokens/round, all rounds."""
    t_stock = d_test.tok_rounds(d_test.tau_of(None, "stock"))
    out = {}
    per = {nm: d_test.tok_rounds(d_test.tau_of(p, k)) for nm, (k, p) in kinds_params.items()}
    gs, gf = groups
    ug = np.unique(np.concatenate([gs, gf]))
    gi_s = np.searchsorted(ug, gs); gi_f = np.searchsorted(ug, gf)
    G = len(ug)
    sum_stock = np.bincount(gi_s, t_stock, G) + np.bincount(gi_f, d_test.fixed_tok, G)
    cnt = np.bincount(gi_s, None, G) + np.bincount(gi_f, None, G)
    sums = {nm: np.bincount(gi_s, v, G) + np.bincount(gi_f, d_test.fixed_tok, G) for nm, v in per.items()}
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(float)
    base = W @ sum_stock / (W @ cnt)
    for nm, s in sums.items():
        rat = (W @ s / (W @ cnt)) / base
        pt = s.sum() / cnt.sum() / (sum_stock.sum() / cnt.sum())
        out[nm] = (s.sum() / cnt.sum(), 100 * (pt - 1), 100 * (np.percentile(rat, 2.5) - 1),
                   100 * (np.percentile(rat, 97.5) - 1))
    return sum_stock.sum() / cnt.sum(), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--split", default="parity", help="parity: odd seeds train, even seeds test")
    a = ap.parse_args()
    recs = []
    for t in a.traces:
        recs += parse(t)
    recs = [r for r in recs if r["wl"] not in ("startup", "?")]
    wls = sorted({r["wl"] for r in recs})
    print("rounds per workload:", {w: sum(1 for r in recs if r["wl"] == w) for w in wls})
    print("spec rounds with q:", sum(1 for r in recs if "L" in r), "of", len(recs))

    train = [r for r in recs if r["seed"] % 2 == 1]
    test = [r for r in recs if r["seed"] % 2 == 0]
    dtr = Data(train)
    real_tr = (dtr.real_acc.sum() + dtr.R + dtr.fixed_tok.sum()) / (dtr.R + len(dtr.fixed_tok))
    print(f"train: {dtr.R} spec rounds + {len(dtr.fixed_tok)} other; realised tok/round {real_tr:.4f}, "
          f"IS stock {dtr.mean_tok(None, 'stock'):.4f}")
    fits = {}
    for kind in ("a", "b", "c"):
        fits[kind] = fit(dtr, kind)
        print(f"fit ({kind}): {fits[kind]}  train tok/round(spec) {dtr.mean_tok(fits[kind], kind, False):.4f} "
              f"vs stock {dtr.mean_tok(None, 'stock', False):.4f}", flush=True)
    rng = np.random.default_rng(7)
    print(f"\nHELD-OUT (even seeds), tokens/round over ALL decode rounds, paired cluster bootstrap "
          f"(cluster = request for real_*, session for agent), {a.boot} resamples")
    print(f"{'subset':16s} {'rounds':>7s} {'realised':>8s} {'stock(IS)':>9s} | " +
          " | ".join(f"{k}: tok/round  gain [95% CI]" for k in ("a", "b", "c")))
    for sub in ["ALL", "real_*", "agent_*"] + wls:
        if sub == "ALL":
            rr = test
        elif sub.endswith("*"):
            rr = [r for r in test if r["wl"].startswith(sub[:-1])]
        else:
            rr = [r for r in test if r["wl"] == sub]
        if not rr:
            continue
        d = Data(rr)
        key = lambda r: hash((r["wl"], r["seed"])) % (2 ** 31)   # request (real_*) / session (agent)
        gs = np.array([key(r) for r in rr if "L" in r], np.int64)
        gf = np.array([key(r) for r in rr if "L" not in r], np.int64)
        realised = (d.real_acc.sum() + d.R + d.fixed_tok.sum()) / (d.R + len(d.fixed_tok))
        stock, res = boot_ratio(d, (gs, gf), {k: (k, fits[k]) for k in fits}, a.boot, rng)
        print(f"{sub:16s} {d.R + len(d.fixed_tok):7d} {realised:8.4f} {stock:9.4f} | " +
              " | ".join(f"{res[k][0]:.4f} {res[k][1]:+.2f}% [{res[k][2]:+.2f}, {res[k][3]:+.2f}]" for k in ("a", "b", "c")))
    d = Data(test)
    print("\nheld-out curve, one global draft temperature t (ALL, tok/round, gain vs stock):")
    st = d.mean_tok(None, "stock")
    print("   " + "  ".join(f"t={t}: {d.mean_tok([t], 'a'):.4f} ({100 * (d.mean_tok([t], 'a') / st - 1):+.2f}%)"
                          for t in (0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)))
    print("\nstock top-1 q bucket shares (held-out spec positions):",
          np.round(np.bincount(d.bucket[d.mask], minlength=len(BUCKETS) - 1) / d.mask.sum(), 3).tolist())


if __name__ == "__main__":
    main()
