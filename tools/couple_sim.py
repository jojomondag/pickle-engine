#!/usr/bin/env python3
"""Acceptance ceiling of draft/target coupling under sampling, from a PICKLE_COUPLE_TRACE dump.

Per verified draft position i the trace holds q_i (the DFlash selector's distribution over its 16
candidates at the request temperature, the one the draft was sampled from) and p_i (the target's
filtered distribution: top-20, temperature, top_p, renormalised; conditioned on anchor + drafts<i).
Policies, per-position acceptance alpha_i:
  argmax-indep : draft = argmax q, target samples independently       -> p(argmax q)
  rejection(t) : draft ~ q_t, speculative rejection sampling          -> sum_x min(p, q_t)   (= max coupling)
  gumbel(t)    : shared Gumbel noise, draft = argmax(log q_t + g), target = argmax(log p + g)
  bound        : p mass on the drafter's 16 candidates (best any q over those candidates can do)
q_t = q^(T/t) renormalised (q = softmax(score/T)), optionally top_p-filtered like the target.
Tokens per round = 1 + sum_{i<k} prod_{j<=i} alpha_j with the round's real k (SIMULATED: p_j for j>0
is conditioned on the prefix the live policy drafted).
usage: couple_sim.py trace.bin [trace2.bin ...] [--temp 0.7] [--draws 256]"""
import argparse, struct, sys
import numpy as np

THINK_END = 248069
CAP = 20
QREC = 176  # sizeof(DraftDistribution), alignas(16)


def parse(path):
    b = open(path, "rb").read()
    off, recs = 0, []
    while off < len(b):
        magic, T, anchor, pos, kind, acc, cnt = struct.unpack_from("<7i", b, off); off += 28
        assert magic == 0x314C5043, (path, off)
        kk = T - 1
        drafts = np.frombuffer(b, np.int32, kk, off); off += 4 * kk
        lic = np.frombuffer(b, np.int32, cnt, off); off += 4 * cnt
        r = dict(T=T, pos=pos, kind=kind, acc=acc, cnt=cnt, drafts=drafts, lic=lic)
        if T >= 2:
            q = []
            for i in range(kk):
                n = struct.unpack_from("<i", b, off)[0]
                ids = np.frombuffer(b, np.int32, CAP, off + 4)
                pr = np.frombuffer(b, np.float32, CAP, off + 4 + 4 * CAP)
                q.append((ids[:n].copy(), pr[:n].astype(np.float64)))
                off += QREC
            sup = np.frombuffer(b, np.int32, T, off); off += 4 * T
            pidx = np.frombuffer(b, np.int32, T * CAP, off).reshape(T, CAP); off += 4 * T * CAP
            ppr = np.frombuffer(b, np.float32, T * CAP, off).reshape(T, CAP); off += 4 * T * CAP
            r["q"] = q
            r["p"] = [(pidx[i, :sup[i]].copy(), ppr[i, :sup[i]].astype(np.float64)) for i in range(T)]
        recs.append(r)
    return recs


def tag_thinking(recs):
    think, last = True, None
    for r in recs:
        if last is not None and r["pos"] < last:
            think = True  # new request (thinking prompt ends with an open <think>)
        r["think"] = think
        if THINK_END in r["lic"]:
            think = False
        last = r["pos"]


def qtemp(qpr, ratio, top_p=None):
    w = np.power(np.maximum(qpr, 1e-300), ratio)
    w /= w.sum()
    if top_p is not None and top_p < 1:
        o = np.argsort(-w); c = np.cumsum(w[o])
        keep = o[: int(np.searchsorted(c, top_p * c[-1]) + 1)]
        m = np.zeros_like(w); m[keep] = w[keep]; w = m / m.sum()
    return w


def dense(ids, pr, u):
    v = np.zeros(len(u)); v[np.searchsorted(u, ids)] = pr; return v


def path_estimates(r):
    """Exact E[tokens | drafted path X] for the traced round (U integrated out):
    token-wise speculative sampling (today) and block verification (Sun et al. 2024, Alg. 2).
    Valid when every draft was drawn from its stored q (kind==1 rounds, q holds the draft)."""
    k = r["T"] - 1
    ratio, sm = [], []
    for i in range(k):
        qids, qpr = r["q"][i]; pids, ppr = r["p"][i]
        d = int(r["drafts"][i])
        qd = qpr[qids == d]; pd = ppr[pids == d]
        if len(qd) == 0 or qd[0] <= 0:
            return None
        ratio.append((pd[0] if len(pd) else 0.0) / qd[0])
    # token-wise
    prod, tok = 1.0, 1.0
    for i in range(k):
        prod *= min(1.0, ratio[i]); tok += prod
    # block verification
    pi, h = 1.0, []
    for i in range(1, k + 1):
        pi = min(pi * ratio[i - 1], 1.0)
        if i < k:
            qids, qpr = r["q"][i]; pids, ppr = r["p"][i]
            u = np.unique(np.concatenate([qids, pids]))
            res = np.maximum(pi * dense(pids, ppr, u) - dense(qids, qpr, u), 0).sum()
            h.append(res / (res + 1 - pi) if res + 1 - pi > 0 else 0.0)
        else:
            h.append(pi)
    eta = 0.0
    for i in range(k):
        eta += 1 - np.prod([1 - x for x in h[i:]])
    return tok, 1 + eta


def path_report(rounds):
    for sel, label in ((None, "ALL"), (True, "THINKING"), (False, "ANSWER")):
        R = [r for r in rounds if sel is None or r["think"] == sel]
        est = [(r, path_estimates(r)) for r in R]
        est = [(r, e) for r, e in est if e is not None]
        if not est:
            continue
        real = np.mean([r["acc"] + 1 for r, _ in est])
        tw = np.array([e[0] for _, e in est]); bv = np.array([e[1] for _, e in est])
        ks = {}
        for r, e in est:
            ks.setdefault(r["T"] - 1, []).append(e)
        print(f"\n== PATH-EXACT {label}: {len(est)} rounds (of {len(R)}), realized tok/round {real:.3f}, "
              f"token-wise E {tw.mean():.3f} (se {tw.std() / np.sqrt(len(tw)):.3f}), block-verify E {bv.mean():.3f}, "
              f"gain {100 * (bv.mean() / tw.mean() - 1):+.2f}% (paired se {100 * (bv - tw).std() / np.sqrt(len(tw)) / tw.mean():.2f}%)")
        print("   by k: " + ", ".join(f"k={kk}: n={len(v)} tw {np.mean([x[0] for x in v]):.3f} bv {np.mean([x[1] for x in v]):.3f}"
                                    for kk, v in sorted(ks.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--taus", default="0.3,0.5,0.7,1.0,1.3")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    taus = [float(x) for x in a.taus.split(",")]

    rounds = []
    for t in a.traces:
        recs = parse(t); tag_thinking(recs)
        rounds += [r for r in recs if r["T"] >= 2 and r["kind"] == 1]
    pols = ["argmax-indep"] + [f"rej({t})" for t in taus] + [f"rej-topp({t})" for t in taus] + \
           [f"gumbel({t})" for t in taus] + [f"gumbel-topp({t})" for t in taus] + ["bound(p on q16)", "rej(oracle tau)"]
    # per round, per position alphas for each policy
    rows = []  # (round_idx, depth, think, {pol: alpha}, realized_accept_at_depth_or_None)
    for ri, r in enumerate(rounds):
        k = r["T"] - 1
        for i in range(k):
            qids, qpr = r["q"][i]
            pids, ppr = r["p"][i]
            if len(qids) == 0:
                continue
            u = np.unique(np.concatenate([qids, pids]))
            P = np.zeros(len(u)); Q = np.zeros(len(u))
            P[np.searchsorted(u, pids)] = ppr
            qi = np.searchsorted(u, qids)
            al = {}
            al["argmax-indep"] = P[qi[np.argmax(qpr)]]
            al["bound(p on q16)"] = P[qi].sum()
            g = rng.gumbel(size=(a.draws, len(u)))
            lp = np.where(P > 0, np.log(np.maximum(P, 1e-300)), -np.inf)
            tgt = np.argmax(lp[None, :] + g, axis=1)
            best = 0.0
            for t in taus:
                for tp, nm in ((None, ""), (a.top_p, "-topp")):
                    Q[:] = 0; Q[qi] = qtemp(qpr, a.temp / t, tp)
                    al[f"rej{nm}({t})"] = np.minimum(P, Q).sum()
                    if tp is None:
                        best = max(best, al[f"rej({t})"])
                    lq = np.where(Q > 0, np.log(np.maximum(Q, 1e-300)), -np.inf)
                    dr = np.argmax(lq[None, :] + g, axis=1)
                    al[f"gumbel{nm}({t})"] = float(np.mean(dr == tgt))
            al["rej(oracle tau)"] = best
            realized = None
            if i <= r["acc"]:
                realized = 1.0 if i < r["acc"] else 0.0
            rows.append((ri, i, r["think"], al, realized))

    def report(sel_think, label):
        R = [x for x in rows if sel_think is None or x[2] == sel_think]
        if not R:
            return
        by_round = {}
        for x in R:
            by_round.setdefault(x[0], []).append(x)
        nr = len(by_round)
        real_tok = np.mean([rounds[ri]["acc"] + 1 for ri in by_round])
        real_k = np.mean([rounds[ri]["T"] - 1 for ri in by_round])
        print(f"\n== {label}: {nr} rounds, {len(R)} draft positions, mean k {real_k:.2f}, "
              f"REALIZED tokens/round {real_tok:.3f}, realized acc/draft "
              f"{np.mean([rounds[ri]['acc'] for ri in by_round]) / real_k:.3f}")
        cond = [x for x in R if x[4] is not None]
        print(f"   realized acceptance at reached positions: {np.mean([x[4] for x in cond]):.4f} (n={len(cond)})")
        print(f"   {'policy':22s} {'alpha(all pos)':>14s} {'alpha|reached':>14s} {'d0':>7s} {'tok/round':>10s} {'vs rej(T)':>9s}")
        base = None
        res = {}
        for pol in pols:
            aall = np.mean([x[3][pol] for x in R])
            areach = np.mean([x[3][pol] for x in cond])
            a0 = np.mean([x[3][pol] for x in R if x[1] == 0])
            toks = []
            for ri, xs in by_round.items():
                xs = sorted(xs, key=lambda x: x[1])
                prod, tot = 1.0, 1.0
                for x in xs:
                    prod *= x[3][pol]; tot += prod
                toks.append(tot)
            res[pol] = (aall, areach, a0, np.mean(toks))
        base = res[f"rej({a.temp})"][3]
        for pol in pols:
            aall, areach, a0, tk = res[pol]
            print(f"   {pol:22s} {aall:14.4f} {areach:14.4f} {a0:7.4f} {tk:10.3f} {100 * (tk / base - 1):+8.1f}%")
    path_report(rounds)
    report(None, "ALL")
    report(True, "THINKING")
    report(False, "ANSWER")


if __name__ == "__main__":
    main()
