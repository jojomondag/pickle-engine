#!/usr/bin/env python3
"""Token-frequency test of speculative sampling (sup-sampling-exact).

  bench/sampling_exact.py collect --serve build/apps/qwengine-serve --arm NAME [--env K=V ...]
                                  --n 2000 [--seed0 1] [--max-tokens 6] --out results/se-NAME.jsonl
  bench/sampling_exact.py test A.jsonl B.jsonl [--positions 2,3,4] [--perm 2000]

collect: starts one server (the bench's command line, port 8096) with PICKLE_RETURN_TOKEN_IDS=1 and
PICKLE_FIRST_CONF=1 (so the first verify round also takes its width from this request's own draft
confidences, as every later round does), sends every PROMPT n times with seeds seed0..seed0+n-1 at
the real sampling settings (T 0.7, top_p 0.95, thinking off) and writes one JSON line per request:
{"p": prompt index, "seed": s, "ids": [generated ids]}. Run it under the GPU flock.

test: per prompt, the empirical distribution of the token at each position (and of each adjacent
pair) in A against B: G statistic with cells of expected count < 5 pooled, chi-square p-value, and a
label-permutation p-value (distribution-free). Prints the total variation distance too.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROMPTS = [
    "Write 6 random digits separated by spaces. Output only the digits.",
    "Name a random animal, a random color and a random country, separated by commas. Output only the three words.",
    "Write one short sentence that starts with 'The'. Make it surprising.",
    "Invent a random 8-letter password of lowercase letters. Output only the password.",
    "Pick a random number between 1 and 100 and write it as a word.",
]
PORT = 8096
TEMP, TOP_P = 0.7, 0.95


def post(body, timeout=120):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def one(p, seed, mt):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROMPTS[p]}], "max_tokens": mt,
            "temperature": TEMP, "top_p": TOP_P, "seed": seed, "enable_thinking": False}
    d = post(body)
    return {"p": p, "seed": seed, "ids": d["token_ids"]}


def collect(a):
    import bench
    env = {"PICKLE_RETURN_TOKEN_IDS": "1", "PICKLE_FIRST_CONF": "1"}
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = bench.server_cmd(a.serve, bench.PACKS["pickle"], PORT)
    log = open(a.out + ".server.log", "w")
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run the finally below: never orphan the server
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
        raise SystemExit(f"port {PORT} already answers (a stale server?)")
    except OSError:
        pass
    srv = subprocess.Popen(cmd, stdout=log, stderr=log, env=bench.server_env(env))
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise SystemExit(f"server exited {srv.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
                break
            except Exception:
                time.sleep(2)
            if time.time() - t0 > 300:
                raise SystemExit("server did not load")
        # warm the controller (confidence EMAs, acceptance estimates) on throwaway seeds
        for s in range(10**6, 10**6 + 40):
            one(s % len(PROMPTS), s, a.max_tokens)
        t1 = time.time()
        done = 0
        with open(a.out, "w") as f, cf.ThreadPoolExecutor(a.workers) as ex:
            # seed-major blocks of all prompts, so a stop at the time budget keeps the prompts balanced
            for s0 in range(a.seed0, a.seed0 + a.n, 50):
                if time.time() - t0 > a.budget:
                    break
                jobs = [(p, s) for s in range(s0, min(s0 + 50, a.seed0 + a.n)) for p in a.prompts]
                for r in ex.map(lambda j: one(j[0], j[1], a.max_tokens), jobs):
                    f.write(json.dumps(r) + "\n")
                done += len(jobs)
        print(f"{a.arm}: {done} requests in {time.time() - t1:.0f}s env={env}", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()


# ---------------------------------------------------------------- statistics (no scipy)
def gammaincc(s, x):
    """Regularized upper incomplete gamma Q(s, x)."""
    if x <= 0:
        return 1.0
    if x < s + 1:  # series for P
        term = 1.0 / s
        tot, n = term, 0
        while abs(term) > 1e-15 * abs(tot) and n < 10000:
            n += 1
            term *= x / (s + n)
            tot += term
        return max(0.0, 1.0 - tot * math.exp(-x + s * math.log(x) - math.lgamma(s)))
    b, c, d = x + 1 - s, 1e300, 1.0 / (x + 1 - s)
    h = d
    for i in range(1, 10000):  # continued fraction for Q
        an = -i * (i - s)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return h * math.exp(-x + s * math.log(x) - math.lgamma(s))


def g_stat(ca, cb, cats):
    na, nb = sum(ca.values()), sum(cb.values())
    g = 0.0
    for k in cats:
        tot = ca.get(k, 0) + cb.get(k, 0)
        for o, n in ((ca.get(k, 0), na), (cb.get(k, 0), nb)):
            e = tot * n / (na + nb)
            if o > 0:
                g += 2 * o * math.log(o / e)
    return g


def pooled(xa, xb):
    """Categories with expected count >= 5 in both samples; the rest pooled into one cell."""
    ca, cb = collections.Counter(xa), collections.Counter(xb)
    na, nb = len(xa), len(xb)
    keep = {k for k in set(ca) | set(cb) if (ca[k] + cb[k]) * min(na, nb) / (na + nb) >= 5}
    m = lambda x: x if x in keep else "_other"
    return [m(x) for x in xa], [m(x) for x in xb]


def compare(xa, xb, perm, rng):
    xa, xb = pooled(xa, xb)
    ca, cb = collections.Counter(xa), collections.Counter(xb)
    cats = sorted(set(ca) | set(cb), key=str)
    g = g_stat(ca, cb, cats)
    df = max(1, len(cats) - 1)
    p_chi = gammaincc(df / 2.0, g / 2.0)
    na, nb = len(xa), len(xb)
    tv = 0.5 * sum(abs(ca.get(k, 0) / na - cb.get(k, 0) / nb) for k in cats)
    p_perm = None
    if perm:
        allx = xa + xb
        hits = 0
        for _ in range(perm):
            rng.shuffle(allx)
            if g_stat(collections.Counter(allx[:na]), collections.Counter(allx[na:]), cats) >= g - 1e-9:
                hits += 1
        p_perm = (hits + 1) / (perm + 1)
    return g, df, p_chi, p_perm, tv


# noncentrality a chi-square test needs for 80 % power at alpha 0.05, by degrees of freedom
_LAMBDA80 = [(1, 7.85), (2, 9.64), (3, 10.91), (4, 11.94), (5, 12.83), (6, 13.63), (8, 15.03), (10, 16.24),
             (15, 18.8), (20, 20.9), (30, 24.4), (50, 30.0)]


def lambda80(df):
    for (d0, l0), (d1, l1) in zip(_LAMBDA80, _LAMBDA80[1:]):
        if df <= d1:
            return l0 + (l1 - l0) * (max(df, d0) - d0) / (d1 - d0)
    return _LAMBDA80[-1][1]


def min_shift(xa, nb, df):
    """Smallest mass eps moved between the two most likely values (TV = eps) that the test finds with 80 %
    power at alpha 0.05: two samples of na and nb give noncentrality na nb/(na+nb) eps^2 (1/p1 + 1/p2)."""
    c = collections.Counter(xa).most_common(2)
    if len(c) < 2:
        return float("nan")
    na = len(xa)
    p1, p2 = c[0][1] / na, c[1][1] / na
    return math.sqrt(lambda80(df) / (na * nb / (na + nb) * (1 / p1 + 1 / p2)))


def load(path):
    by = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        by[r["p"]].append(r["ids"])
    return by


def tok(ids, pos):
    return ids[pos - 1] if len(ids) >= pos else -1  # -1 = ended before this position


def test(a):
    A, B = load(a.a), load(a.b)
    rng = random.Random(1)
    positions = [int(x) for x in a.positions.split(",")]
    worst = 1.0
    rows = []
    for p in sorted(set(A) & set(B)):
        for pos in positions:
            for kind in ("tok", "pair"):
                if kind == "pair" and pos == positions[0]:
                    continue
                f = (lambda ids: tok(ids, pos)) if kind == "tok" else (lambda ids: (tok(ids, pos - 1), tok(ids, pos)))
                g, df, pc, pp, tv = compare([f(x) for x in A[p]], [f(x) for x in B[p]], a.perm, rng)
                worst = min(worst, pc)
                ms = min_shift([f(x) for x in A[p]], len(B[p]), df)
                rows.append((p, kind, pos, len(A[p]), len(B[p]), df, g, pc, pp, tv, ms))
                print(f"p{p} {kind:4s} pos{pos}: nA={len(A[p])} nB={len(B[p])} cells={df + 1} G={g:7.2f} "
                      f"p_chi={pc:.4f} p_perm={pp if pp is None else round(pp, 4)} TV={tv:.4f} "
                      f"resolves(80%)={ms:.4f}", flush=True)
    m = len(rows)
    # Fisher's combination over all tests (they share samples, so read it as a summary, not exact)
    chi = -2 * sum(math.log(max(r[7], 1e-300)) for r in rows)
    print(f"Fisher combined: X2={chi:.1f} df={2 * m} p={gammaincc(m, chi / 2):.4g}")
    print(f"tests {m}; smallest p_chi {worst:.4g}; Bonferroni threshold at 0.05: {0.05 / m:.4g}; "
          f"count p_chi<0.05: {sum(r[7] < 0.05 for r in rows)} (expected under H0 ~{0.05 * m:.1f})")


def entropy(a):
    A = load(a.a)
    for p in sorted(A):
        for pos in range(1, a.max_pos + 1):
            c = collections.Counter(tok(x, pos) for x in A[p])
            n = sum(c.values())
            h = -sum(v / n * math.log2(v / n) for v in c.values())
            top = c.most_common(3)
            print(f"p{p} pos{pos}: n={n} H={h:.2f} bits cats={len(c)} top={[(k, round(v / n, 3)) for k, v in top]}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--serve", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--env", action="append", default=[])
    c.add_argument("--n", type=int, default=1000)
    c.add_argument("--seed0", type=int, default=1)
    c.add_argument("--max-tokens", type=int, default=6)
    c.add_argument("--prompts", type=lambda s: [int(x) for x in s.split(",")], default=list(range(len(PROMPTS))))
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--budget", type=float, default=1000, help="seconds from server start to stop sending")
    c.add_argument("--out", required=True)
    t = sp.add_parser("test")
    t.add_argument("a")
    t.add_argument("b")
    t.add_argument("--positions", default="2,3,4,5")
    t.add_argument("--perm", type=int, default=0)
    e = sp.add_parser("entropy")
    e.add_argument("a")
    e.add_argument("--max-pos", type=int, default=6)
    a = ap.parse_args()
    {"collect": collect, "test": test, "entropy": entropy}[a.cmd](a)


if __name__ == "__main__":
    main()
