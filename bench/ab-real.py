#!/usr/bin/env python3
"""Paired, interleaved A/B of two qwengine-serve builds (or one build under two env sets) on the
real-settings decode bench (sampling + thinking, the same prompts / sampling / max tokens / server
flags as bench/bench.py's `real`), on ONE machine and ONE GPU.

  bench/ab-real.py --a build-a/apps/qwengine-serve --b build-b/apps/qwengine-serve [--rounds 2] [--seeds 48]
  bench/ab-real.py --a X --b X --tag aa            # A/A: the noise floor self-test
  bench/ab-real.py --a X --b X --env-b PICKLE_SPEC_K=4 --tag k4

Why (results/*.server.log, iter12-24): the same build gives real = 750..859 run to run. Per request
the speed reproduces to ~0.1-0.3% whenever the server samples the SAME token path (the seed is
honoured: counter-based RNG keyed by seed+position), but in roughly a third of the runs the path flips
(GPU non-deterministic reductions; the speculation controller's state, which lives for the whole
server, carries a flip into the following requests), and a different path is a ~6-10% different speed
per request. So: many seeds (distinct paths), A and B alternately in ABBA order (cancels drift), every
(prompt, seed) is a pair, and the CI is a bootstrap over the pairs.

Run order: rounds of A,B then B,A (A B B A A B B A ...), one server alive at a time, a fresh server per
run. Every run sends the same (prompt, seed) list in the same order (seed-major: chat, code, mixed for
seed 1, then seed 2, ...). Per pair and side, speed = sum(tokens-1)/sum(decode seconds) over the runs.

Statistic: the geomean of the per-pair B/A ratios with a 95% CI from a CLUSTER bootstrap: whole A-runs and
whole B-runs are resampled (a path flip is per server and moves all of its requests, iter28 A/A on aidator),
pairs stratified by prompt inside, widened for the small run count (a heuristic: if every run of a side
happened to land in one flip state, no widening recovers that variance, so with < 4 runs per side or unequal
flip counts per side the verdict line adds "run more rounds"). A and B runs are resampled independently, not
as ABBA blocks: slow drift then inflates the run spread (a wider, conservative CI) while ABBA keeps the
point estimate unbiased; the self-test checks a drifting A/A. Verdicts: WIN / LOSS / INCONCLUSIVE (the CI
spans 0; the line says what |delta| the run could resolve) / INVALID (some request failed). When fewer than
90% of the pairs sampled the same token path on both sides (the lever changes numerics or width
choices, or the server is non-deterministic), the primary statistic switches to the tokens-weighted
throughput ratio (sum tokens / sum time per side over all pairs, the same pair bootstrap): it weighs
every token equally, so short generations (noisy tok/s) and path-length luck count less.

Does NOT touch the live server on :8090 (the caller stops it first and starts it after; this script
refuses to run while :8090 answers unless --allow-live). Takes flock ~/.pickle-gpu.lock unless --no-lock.
Started under `flock ~/.pickle-gpu.lock ...` already (a parent holds the lock): it notices and runs under the
parent's lock instead of waiting for itself forever; --no-lock says the same explicitly.
Writes results/ab-<tag>.json (+ results/ab-<tag>.<run>.server.log per run).
"""
import argparse, atexit, statistics, fcntl, importlib.util, json, math, os, random, shutil, signal, subprocess, sys, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pickle_bench", os.path.join(HERE, "bench.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)          # bench.py runs nothing on import (argv parsing is under __main__)

LIVE_PORT = 8090
MIN_RUNS_PER_SIDE = 4                    # below this, or with unequal flip counts, the verdict says "run more rounds"
_live = []                               # the currently running server (Popen), for the cleanup paths


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- server lifecycle
def kill_server(p, grace=30):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=10)


def kill_all():
    while _live:
        kill_server(_live.pop())


def _on_signal(signum, _frame):
    kill_all()
    raise SystemExit(128 + signum)


def port_answers(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
        return True
    except Exception:
        return False


def start_server(serve, env_extra, port, logpath, timeout, cmd_fn):
    if port_answers(port):
        raise RuntimeError(f"port {port} already answers before start (a stale server?)")
    logf = open(logpath, "w")
    p = subprocess.Popen(cmd_fn(serve, port), stdout=logf, stderr=logf, env=bench.server_env(env_extra),
                         start_new_session=True)
    _live.append(p)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            raise RuntimeError(f"server exited with {p.returncode} during load (log {logpath})")
        try:
            d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3))
            if d.get("data"):
                _first_server.append(1)          # loaded and answering: the first-server guard is satisfied
                return p, time.time() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server did not load within {timeout}s (log {logpath})")


def stop_server(p, port):
    kill_server(p)
    if p in _live:
        _live.remove(p)
    for _ in range(40):                  # the port must be free before the other side starts
        if not port_answers(port):
            return
        time.sleep(0.25)


def gpu_state(enabled):
    if not enabled or not shutil.which("nvidia-smi"):
        return {}
    q = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        return dict(zip(q.split(","), [v.strip() for v in out.split(",")]))
    except Exception:
        return {}


# ---------------------------------------------------------------- statistics
def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def side_speed(runs):
    """Tokens-weighted decode tok/s over a list of request records (sum tokens-1 / sum seconds)."""
    tok = sum(r["tokens"] - 1 for r in runs)
    sec = sum((r["tokens"] - 1) / r["decode"] for r in runs)
    return tok / sec if sec > 0 else 0.0


def pair_table(records, prompts, seeds):
    """records: list of dicts {side, run, prompt, seed, decode, tokens, ...} -> per-pair summary."""
    pairs = []
    for k in prompts:
        for s in seeds:
            a = [r for r in records if r["side"] == "A" and r["prompt"] == k and r["seed"] == s and r["decode"] > 0]
            b = [r for r in records if r["side"] == "B" and r["prompt"] == k and r["seed"] == s and r["decode"] > 0]
            if not a or not b:
                continue
            pa, pb = {r["path"] for r in a}, {r["path"] for r in b}
            pairs.append({
                "prompt": k, "seed": s, "a": side_speed(a), "b": side_speed(b),
                "a_tok": sum(r["tokens"] - 1 for r in a), "b_tok": sum(r["tokens"] - 1 for r in b),
                "a_sec": sum((r["tokens"] - 1) / r["decode"] for r in a),
                "b_sec": sum((r["tokens"] - 1) / r["decode"] for r in b),
                "a_tokens_mean": sum(r["tokens"] for r in a) / len(a), "b_tokens_mean": sum(r["tokens"] for r in b) / len(b),
                "a_dn": sum(r["draft_n"] for r in a), "a_da": sum(r["draft_acc"] for r in a),
                "b_dn": sum(r["draft_n"] for r in b), "b_da": sum(r["draft_acc"] for r in b),
                "a_paths": len(pa), "b_paths": len(pb), "same_path": pa == pb and len(pa) == 1,
            })
            pairs[-1]["ratio"] = pairs[-1]["b"] / pairs[-1]["a"]
    return pairs


def stat_geomean(pairs):
    return geomean([p["ratio"] for p in pairs])


def stat_tokw(pairs):
    a = sum(p["a_tok"] for p in pairs) / sum(p["a_sec"] for p in pairs)
    b = sum(p["b_tok"] for p in pairs) / sum(p["b_sec"] for p in pairs)
    return b / a


def bootstrap(pairs, stat, n=10000, rng_seed=12345):
    """Point estimate and percentile 95% CI of stat over a resampling of the pairs, stratified by
    prompt (each resample keeps every prompt's pair count, so the prompt mix stays fixed).
    Pairs only: it ignores run-level noise; the verdict uses cluster_bootstrap below."""
    rng = random.Random(rng_seed)
    by = {}
    for p in pairs:
        by.setdefault(p["prompt"], []).append(p)
    groups = list(by.values())
    vals = []
    for _ in range(n):
        sample = []
        for g in groups:
            sample.extend(g[rng.randrange(len(g))] for _ in range(len(g)))
        vals.append(stat(sample))
    vals.sort()
    return stat(pairs), vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def run_cells(records, prompts, seeds):
    """-> ({"A": [run ids], "B": [...]}, cells {(run, prompt, seed): (tokens-1, seconds)}, keys [(prompt, seed)]
    of the pairs complete on both sides)."""
    cells, side_runs = {}, {"A": [], "B": []}
    for r in records:
        if r["run"] not in side_runs[r["side"]]:
            side_runs[r["side"]].append(r["run"])
        if r["decode"] > 0:
            cells[(r["run"], r["prompt"], r["seed"])] = (r["tokens"] - 1, (r["tokens"] - 1) / r["decode"])
    keys = []
    for k in prompts:
        for s in seeds:
            if any((x, k, s) in cells for x in side_runs["A"]) and any((x, k, s) in cells for x in side_runs["B"]):
                keys.append((k, s))
    return side_runs, cells, keys


def _clustered_stats(side_runs, cells, keys_w, ra, rb):
    """tokens-weighted ratio and geomean pair ratio for A-runs ra, B-runs rb (lists, repeats allowed) and
    pair keys with weights keys_w [((prompt, seed), w)]."""
    tot = {"A": [0.0, 0.0], "B": [0.0, 0.0]}
    lsum = wsum = 0.0
    for key, w in keys_w:
        sp = {}
        for side, rr in (("A", ra), ("B", rb)):
            t = s = 0.0
            for x in rr:
                c = cells.get((x, key[0], key[1]))
                if c:
                    t += c[0]; s += c[1]
            sp[side] = (t, s)
        if sp["A"][1] <= 0 or sp["B"][1] <= 0:
            continue
        for side in ("A", "B"):
            tot[side][0] += w * sp[side][0]; tot[side][1] += w * sp[side][1]
        lsum += w * math.log((sp["B"][0] / sp["B"][1]) / (sp["A"][0] / sp["A"][1])); wsum += w
    if wsum == 0:
        return None
    tokw = (tot["B"][0] / tot["B"][1]) / (tot["A"][0] / tot["A"][1])
    return tokw, math.exp(lsum / wsum)


def cluster_bootstrap(records, prompts, seeds, n=10000, rng_seed=12345):
    """Two-level (cluster) bootstrap: resample whole A-runs and whole B-runs with replacement (a server
    run is the unit of the dominant noise: a path flip moves every request of that server), and inside,
    the (prompt, seed) pairs stratified by prompt (the same pair draw for both sides, so pairing holds).
    With few runs per side the plain percentile CI is too narrow (a bootstrap of n clusters has
    variance (n-1)/n of the true one, and the run-level spread is itself estimated from n values), so the
    log-deviations from the point estimate are widened by sqrt(n/(n-1)) and by t(df)/z, df = nA+nB-2.
    -> {"tokens_weighted_ratio": (pt, lo, hi), "geomean_pair_ratio": (pt, lo, hi)}"""
    side_runs, cells, keys = run_cells(records, prompts, seeds)
    ra0, rb0 = side_runs["A"], side_runs["B"]
    if not keys or not ra0 or not rb0:
        return None
    point = _clustered_stats(side_runs, cells, [(k, 1) for k in keys], ra0, rb0)
    by = {}
    for k in keys:
        by.setdefault(k[0], []).append(k)
    rng = random.Random(rng_seed)
    vals = ([], [])
    for _ in range(n):
        ra = [ra0[rng.randrange(len(ra0))] for _ in ra0]
        rb = [rb0[rng.randrange(len(rb0))] for _ in rb0]
        w = {}
        for g in by.values():
            for _ in g:
                k = g[rng.randrange(len(g))]
                w[k] = w.get(k, 0) + 1
        st = _clustered_stats(side_runs, cells, list(w.items()), ra, rb)
        if st:
            vals[0].append(math.log(st[0])); vals[1].append(math.log(st[1]))
    na, nb = len(ra0), len(rb0)
    df = max(1, na + nb - 2)
    small = math.sqrt(max(na / max(1, na - 1), nb / max(1, nb - 1)))   # n/(n-1) bias, worst side
    widen = small * _t975(df) / 1.959964
    out = {}
    for name, v, pt in (("tokens_weighted_ratio", vals[0], point[0]), ("geomean_pair_ratio", vals[1], point[1])):
        v.sort()
        m = len(v)
        lo, hi = v[int(0.025 * m)], v[int(0.975 * m) - 1]
        c = math.log(pt)
        out[name] = (pt, math.exp(c + (lo - c) * widen), math.exp(c + (hi - c) * widen))
    return out


def _t975(df):
    """Two-sided 95% Student-t quantile (table; df >= 30 -> normal-ish)."""
    tab = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
           10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101, 20: 2.086, 25: 2.060, 30: 2.042}
    if df in tab:
        return tab[df]
    if df > 30:
        return 1.96 + 2.4 / df
    lower = max(k for k in tab if k < df)
    return tab[lower]


def flipped_runs(records):
    """Path flips are per server: for each side and (prompt, seed) the canonical path is the most common one
    over that side's runs (per side, so a lever that changes numerics is not counted as flips); a run is
    'flipped' when more than half of its requests are off its side's canonical path.
    -> {"A": [run ids], "B": [...]}"""
    by = {}
    for r in records:
        if r.get("path"):
            by.setdefault((r["side"], r["prompt"], r["seed"]), []).append(r["path"])
    canon = {k: max(set(v), key=v.count) for k, v in by.items()}
    off, tot, side = {}, {}, {}
    for r in records:
        if not r.get("path"):
            continue
        side[r["run"]] = r["side"]
        tot[r["run"]] = tot.get(r["run"], 0) + 1
        off[r["run"]] = off.get(r["run"], 0) + (r["path"] != canon[(r["side"], r["prompt"], r["seed"])])
    out = {"A": [], "B": []}
    for x in sorted(tot):
        if off[x] * 2 > tot[x]:
            out[side[x]].append(x)
    return out


MIN_EFFECT_PCT = 0.3        # the smallest |delta| any verdict may call a WIN or LOSS


def min_effect_pct(pair_sd_pct, n_pairs):
    """Verdict floor: max(0.3 %, 3 x per-pair sd / sqrt(n)). With identical token paths the per-pair sd is
    ~0.13 % and the CI gets narrower than the run-to-run drift of a server (an A/A printed WIN +0.05 %);
    a difference below the floor is not a result, whatever the CI says."""
    se = 3.0 * pair_sd_pct / math.sqrt(n_pairs) if n_pairs > 0 else float("inf")
    return max(MIN_EFFECT_PCT, se)


def verdict(point, lo, hi, floor_pct=0.0):
    pct = lambda x: 100.0 * (x - 1.0)
    if lo > 1.0:
        v = "WIN"
    elif hi < 1.0:
        v = "LOSS"
    else:   # a CI spanning 0 is not evidence of no difference: say what this run could have seen
        res = max(pct(point) - pct(lo), pct(hi) - pct(point))
        v = f"INCONCLUSIVE (CI spans 0; this run resolves only |delta| > ~{res:.1f}%)"
    if v in ("WIN", "LOSS") and abs(pct(point)) < floor_pct:
        v = f"INCONCLUSIVE (|delta| {abs(pct(point)):.2f}% < minimum effect {floor_pct:.2f}%)"
    return f"B vs A: {pct(point):+.1f}% [{pct(lo):+.1f}, {pct(hi):+.1f}] -> {v}", v.split()[0]


def summarize(records, prompts, seeds, n_boot=10000, same_path_needed=0.9):
    pairs = pair_table(records, prompts, seeds)
    if not pairs:
        return {"error": "no complete pairs"}, pairs
    same = sum(p["same_path"] for p in pairs) / len(pairs)
    a_self = sum(p["a_paths"] == 1 for p in pairs) / len(pairs)   # every A run of the pair: same text
    b_self = sum(p["b_paths"] == 1 for p in pairs) / len(pairs)
    cb = cluster_bootstrap(records, prompts, seeds, n_boot)
    g, t = cb["geomean_pair_ratio"], cb["tokens_weighted_ratio"]
    g_pairs = bootstrap(pairs, stat_geomean, n_boot)        # the old pairs-only CI, for reference
    t_pairs = bootstrap(pairs, stat_tokw, n_boot)
    flips = flipped_runs(records)
    primary = "geomean_pair_ratio" if same >= same_path_needed else "tokens_weighted_ratio"
    point, lo, hi = g if primary == "geomean_pair_ratio" else t
    logs = [math.log(p["ratio"]) for p in pairs]
    pair_sd = 100 * max(0.0, sum(x * x for x in logs) / len(logs) - (sum(logs) / len(logs)) ** 2) ** 0.5
    floor = min_effect_pct(pair_sd, len(pairs))
    line, word = verdict(point, lo, hi, floor)
    failed = {}                                   # run -> failed requests; a short run shifts the prompt mix
    for r in records:
        if r["decode"] <= 0:
            failed[r["run"]] = failed.get(r["run"], 0) + 1
    runs_per_side = {sd: len({x["run"] for x in records if x["side"] == sd}) for sd in "AB"}
    if failed:
        word = "INVALID"
        line += f"  => INVALID: {sum(failed.values())} failed requests in runs {sorted(failed)}; rerun"
    else:
        why = []
        if min(runs_per_side.values()) < MIN_RUNS_PER_SIDE:
            why.append(f"fewer than {MIN_RUNS_PER_SIDE} runs per side")
        if len(flips["A"]) != len(flips["B"]):
            why.append(f"path flips differ between sides (A {len(flips['A'])}, B {len(flips['B'])})")
        if why:
            line += f"  -- run more rounds: {'; '.join(why)} (the run-level spread is poorly estimated)"
    per_prompt = {}
    for k in prompts:
        pp = [p for p in pairs if p["prompt"] == k]
        if not pp:
            continue
        gp = bootstrap(pp, stat_geomean, max(2000, n_boot // 5))
        acc = lambda side: (sum(p[side + "_da"] for p in pp) / max(1, sum(p[side + "_dn"] for p in pp)))
        per_prompt[k] = {
            "pairs": len(pp), "ratio": gp[0], "ci": [gp[1], gp[2]],
            "a_tok_s": sum(p["a_tok"] for p in pp) / sum(p["a_sec"] for p in pp),
            "b_tok_s": sum(p["b_tok"] for p in pp) / sum(p["b_sec"] for p in pp),
            "a_accept": acc("a"), "b_accept": acc("b"),
            "a_tokens": sum(p["a_tokens_mean"] for p in pp) / len(pp),
            "b_tokens": sum(p["b_tokens_mean"] for p in pp) / len(pp),
            "same_path": sum(p["same_path"] for p in pp) / len(pp),
        }
    s = {
        "pairs": len(pairs), "same_path_frac": same, "a_self_consistent": a_self, "b_self_consistent": b_self,
        "geomean_pair_ratio": {"point": g[0], "ci": [g[1], g[2]]},
        "tokens_weighted_ratio": {"point": t[0], "ci": [t[1], t[2]]},
        "ci_method": "cluster bootstrap over server runs (x pairs by prompt), small-n widened",
        "pairs_only_ci": {"geomean_pair_ratio": [g_pairs[1], g_pairs[2]], "tokens_weighted_ratio": [t_pairs[1], t_pairs[2]]},
        "runs_per_side": runs_per_side, "failed_requests_per_run": failed,
        "flipped_runs": flips,
        "primary": primary, "min_effect_pct": floor, "verdict": word, "verdict_line": line, "per_prompt": per_prompt,
        "pair_log_ratio_sd_pct": 100 * (sum(math.log(p["ratio"]) ** 2 for p in pairs) / len(pairs)
                                        - (sum(math.log(p["ratio"]) for p in pairs) / len(pairs)) ** 2) ** 0.5,
    }
    return s, pairs


def run_order(rounds):
    """ABBA across rounds: round 0 = A,B; round 1 = B,A; ... -> A B B A A B B A."""
    order = []
    for r in range(rounds):
        order += ["A", "B"] if r % 2 == 0 else ["B", "A"]
    return order


def print_report(s, runs, args):
    log("")
    log(f"=== ab-real {args.tag}: {s['pairs']} pairs ({len(args.prompts)} prompts x {len(args.seed_list)} seeds), "
        f"{len(runs)} runs ({' '.join(r['side'] for r in runs)})")
    log("run  side  load_s  tok/s(tokW)  requests  gpu")
    for r in runs:
        log(f"{r['index']:3d}  {r['side']:4s}  {r.get('load_s', 0):6.1f}  {r.get('tok_s', 0):11.1f}  {r.get('n', 0):8d}  {r.get('gpu', {})}")
    log(f"same token path A vs B: {100 * s['same_path_frac']:.0f}% of pairs   "
        f"(A runs self-consistent {100 * s['a_self_consistent']:.0f}%, B {100 * s['b_self_consistent']:.0f}%)")
    if s["failed_requests_per_run"]:
        log(f"FAILED requests per run: {s['failed_requests_per_run']}")
    fl, nr = s["flipped_runs"], s["runs_per_side"]
    log(f"runs flipped off the canonical token path: A {len(fl['A'])}/{nr['A']} {fl['A']}, "
        f"B {len(fl['B'])}/{nr['B']} {fl['B']}   (a flip moves every request of that server)")
    if s["same_path_frac"] < 0.9:
        log("NOTE: A and B mostly sampled DIFFERENT token paths for the same (prompt, seed): pairs are not the same")
        log("      tokens, so the verdict uses the tokens-weighted throughput ratio (path luck averages over pairs).")
    log("prompt         pairs   A tok/s   B tok/s   B/A [95% CI]              acc A/B        tokens A/B   same-path")
    for k, v in s["per_prompt"].items():
        log(f"{k:14s} {v['pairs']:5d}  {v['a_tok_s']:8.1f}  {v['b_tok_s']:8.1f}   {100 * (v['ratio'] - 1):+5.1f}% "
            f"[{100 * (v['ci'][0] - 1):+5.1f}, {100 * (v['ci'][1] - 1):+5.1f}]   {v['a_accept']:.3f}/{v['b_accept']:.3f}"
            f"   {v['a_tokens']:6.0f}/{v['b_tokens']:6.0f}   {100 * v['same_path']:.0f}%")
    g, t = s["geomean_pair_ratio"], s["tokens_weighted_ratio"]
    log(f"geomean pair ratio     {100 * (g['point'] - 1):+.2f}% [{100 * (g['ci'][0] - 1):+.2f}, {100 * (g['ci'][1] - 1):+.2f}]"
        f"{'   <- primary' if s['primary'] == 'geomean_pair_ratio' else ''}")
    log(f"tokens-weighted ratio  {100 * (t['point'] - 1):+.2f}% [{100 * (t['ci'][0] - 1):+.2f}, {100 * (t['ci'][1] - 1):+.2f}]"
        f"{'   <- primary' if s['primary'] == 'tokens_weighted_ratio' else ''}")
    pc = s["pairs_only_ci"]["tokens_weighted_ratio"]
    log(f"(CIs: cluster bootstrap over server runs; the old pairs-only tokens-weighted CI would be "
        f"[{100 * (pc[0] - 1):+.2f}, {100 * (pc[1] - 1):+.2f}])")
    log(f"per-pair log-ratio sd  {s['pair_log_ratio_sd_pct']:.2f}%")
    log(s["verdict_line"])


# ---------------------------------------------------------------- main
def lock_holder_ancestor(path):
    """Is the lock on `path` held by one of our ancestors (a `flock FILE cmd` wrapper)?
    -> (pid, True)  an ancestor has the file open AND /proc/locks shows an active (not waiting) FLOCK on
                    the file's inode owned by that same pid: proven, run under it;
       (pid, False) an ancestor has the file open but is not the proven holder (in doubt: refuse);
       (None, False) no ancestor has it open.
    Matches the inode only: on btrfs /proc/locks shows the superblock device, not st_dev (aidator: 00:1e vs
    0:35), which hung an A/A for 17 min (iter28). inode + the ancestor's pid + the open fd together pin it."""
    try:
        want = os.path.realpath(path)
        ino = os.stat(path).st_ino
        holders = set()
        for line in open("/proc/locks"):
            f = line.split()   # "N: FLOCK  ADVISORY  WRITE <pid> <maj:min:ino> 0 EOF"; waiters have "->" at f[1]
            if len(f) >= 6 and f[1] == "FLOCK" and f[4].isdigit() and f[5].rsplit(":", 1)[-1] == str(ino):
                holders.add(int(f[4]))
        opener = None
        pid = os.getppid()
        while pid > 1:
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    try:
                        if os.readlink(f"/proc/{pid}/fd/{fd}") == want:
                            if pid in holders:
                                return pid, True
                            opener = opener or pid
                            break
                    except OSError:
                        pass
            except OSError:
                pass
            pid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        return opener, False
    except Exception:
        return None, False


_first_server = []


def first_server_guard(seconds):
    """Once this process holds (or runs under) the GPU lock, the first server must be loaded and answering
    /v1/models within `seconds`; else exit with an error instead of sitting on the lock and blocking the queue."""
    import threading

    def fire():
        if not _first_server:
            print(f"ERROR: no server loaded within {seconds:.0f}s of taking the GPU lock; exiting so the "
                  f"lock queue moves on", file=sys.stderr, flush=True)
            kill_all()
            os._exit(3)
    t = threading.Timer(seconds, fire)
    t.daemon = True
    t.start()
    return t


def parse_env(items):
    env = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--env-a/--env-b want K=V, got {it!r}")
        k, v = it.split("=", 1)
        env[k] = v
    return env


def agent_wall_summary(records, n_boot=10000, rng_seed=12345):
    """Agent workload: per (turn, seed) pair the mean turn wall time per side over its runs; the
    statistic is the geomean of the B/A wall ratios (<1 = B faster) with a pair bootstrap CI, plus
    per-side medians of wall, fixed cost, prefill and decode ms and the same-path fraction."""
    by = {}
    for r in records:
        if r.get("error") or not r.get("wall"):
            continue
        by.setdefault((r["prompt"], r["seed"]), {}).setdefault(r["side"], []).append(r)
    pairs = [(sum(x["wall"] for x in v["A"]) / len(v["A"]), sum(x["wall"] for x in v["B"]) / len(v["B"]),
              {x["path"] for x in v["A"]} == {x["path"] for x in v["B"]})
             for v in by.values() if "A" in v and "B" in v]
    if not pairs:
        return {"error": "no pairs"}
    logr = [math.log(b / a) for a, b, _ in pairs]
    rng = random.Random(rng_seed)
    boots = sorted(math.exp(sum(rng.choice(logr) for _ in logr) / len(logr)) for _ in range(n_boot))
    med = lambda side, k: round(statistics.median(r[k] for r in records if r["side"] == side and not r.get("error")
                                                  and k in r), 2)
    return {"pairs": len(pairs), "wall_ratio_b_over_a": round(math.exp(sum(logr) / len(logr)), 4),
            "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)],
            "same_path": round(sum(1 for *_, same in pairs if same) / len(pairs), 3),
            **{f"{side}_{k}_med": med(side, k) for side in "AB" for k in ("wall", "fixed_ms", "prompt_ms", "predicted_ms")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--a", required=True, help="qwengine-serve binary for side A")
    ap.add_argument("--b", required=True, help="qwengine-serve binary for side B (same path as --a for an A/A or env A/B)")
    ap.add_argument("--env-a", action="append", default=[], metavar="K=V", help="extra env for A (repeatable)")
    ap.add_argument("--env-b", action="append", default=[], metavar="K=V", help="extra env for B (repeatable)")
    ap.add_argument("--rounds", type=int, default=2, help="rounds; each round = one A run + one B run, ABBA order (default 2)")
    ap.add_argument("--seeds", type=int, default=48, help="seeds per prompt, 1..N (default 48; bench.py uses 4)")
    ap.add_argument("--seed-base", type=int, default=1, help="first seed (default 1 = bench.py's seeds 1-4 first)")
    ap.add_argument("--prompts", default=",".join(bench.REAL), help="comma list of bench.REAL keys")
    ap.add_argument("--max-tokens", type=int, default=0, help="override bench's max tokens (0 = bench's, 1500)")
    ap.add_argument("--workload", choices=["real", "agent", "agent2"], default="real",
                    help="real = bench.REAL prompts; agent = bench.py real_agent sessions (pairs = (turn, seed)); "
                         "agent2 = real_agent2 (bench/agent2.py, the representative agent shape; seed s replays history "
                         "(s-1)%%3 at its depth with sampling seed s; pairs = (turn, seed))")
    ap.add_argument("--agent-depth", type=int, default=150000, help="agent: stable prefix size in tokens")
    ap.add_argument("--agent-turns", type=int, default=12, help="agent: scored short turns per session")
    ap.add_argument("--agent-nothink", action="store_true",
                    help="agent: thinking explicitly off (real_agent_nothink); default sends no thinking field")
    ap.add_argument("--warmup", type=int, default=1, help="unscored requests after each load (default 1)")
    ap.add_argument("--tag", default=time.strftime("%m%d-%H%M"))
    ap.add_argument("--port", type=int, default=bench.PORT)
    ap.add_argument("--request-timeout", type=float, default=120.0, help="hard cap per request, seconds")
    ap.add_argument("--start-timeout", type=float, default=300.0, help="hard cap per server load, seconds")
    ap.add_argument("--pack", default=bench.PACKS["pickle"], help="model pack under ~/Work/basalt-test/ckpt")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--no-lock", action="store_true", help="do not take the GPU lock (use when a parent `flock ~/.pickle-gpu.lock` holds it; "
                    "detected automatically too)")
    ap.add_argument("--first-server-timeout", type=float, default=120.0,
                    help="exit with an error if no server was started this long after taking the lock (default 120)")
    ap.add_argument("--lock-file", default=os.path.expanduser("~/.pickle-gpu.lock"))
    ap.add_argument("--allow-live", action="store_true", help="run even while the live server answers on :8090")
    ap.add_argument("--no-gpu-tools", action="store_true", help="skip lact/nvidia-smi (tests)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--settle", type=float, default=2.0, help="seconds between load and the first request (bench: 2)")
    args = ap.parse_args(argv)
    args.prompts = [k.strip() for k in args.prompts.split(",") if k.strip()]
    for k in args.prompts:
        if args.workload == "agent":
            break
        if k not in bench.REAL:
            raise SystemExit(f"unknown prompt {k!r}; choose from {list(bench.REAL)}")
    args.seed_list = list(range(args.seed_base, args.seed_base + args.seeds))
    env_a, env_b = parse_env(args.env_a), parse_env(args.env_b)
    for path in (args.a, args.b):
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            raise SystemExit(f"not an executable: {path}")
    if args.rounds < 1 or args.seeds < 1:
        raise SystemExit("--rounds and --seeds must be >= 1")
    if not args.allow_live and args.port != LIVE_PORT and port_answers(LIVE_PORT):
        raise SystemExit(f"the live server answers on :{LIVE_PORT} and would share the GPU; stop it first "
                         f"(PICKLE_BENCH=1 basalt-serve stop) or pass --allow-live")
    if args.port == LIVE_PORT:
        raise SystemExit(f"--port {LIVE_PORT} is the live server's port; pick another")

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"ab-{args.tag}.json")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)
    atexit.register(kill_all)

    lock_fd = None
    if not args.no_lock:
        lock_fd = os.open(args.lock_file, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder, proven = lock_holder_ancestor(args.lock_file)
            if holder and proven:
                log(f"the GPU lock {args.lock_file} is held by my parent process {holder} (flock wrapper): "
                    f"running under that lock (pass --no-lock to say so explicitly)")
                os.close(lock_fd); lock_fd = None
            elif holder:
                raise SystemExit(f"ancestor {holder} has {args.lock_file} open but is not the proven lock holder; "
                                 f"refusing to run unlocked or to wait on myself. If your wrapper holds the lock, "
                                 f"pass --no-lock; else start without the wrapper.")
            else:
                log(f"waiting for the GPU lock {args.lock_file} ...")
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
    first_server_guard(args.first_server_timeout)

    bench.PORT = args.port               # bench.post() reads the module global at call time
    stem = args.pack
    agent = args.workload in ("agent", "agent2")
    if agent:
        args.prompts = [f"t{i}" for i in range(1, args.agent_turns + 1)]
        args.warmup = 0            # the session's first (full-prefix) turn is unscored and warms up
    cmd_fn = lambda serve, port: bench.server_cmd(serve, stem, port, agent=agent)
    sides = {"A": (args.a, env_a), "B": (args.b, env_b)}
    order = run_order(args.rounds)
    plan = [(s, k) for s in args.seed_list for k in args.prompts]
    meta = {"tag": args.tag, "a": os.path.abspath(args.a), "b": os.path.abspath(args.b), "env_a": env_a, "env_b": env_b,
            "warmup_seed_fixed": {sd: bench.warmup_seed_fixed(bench.server_env(e)) for sd, e in (("A", env_a), ("B", env_b))},
            "rounds": args.rounds, "order": order, "prompts": args.prompts, "seeds": args.seed_list,
            "max_tokens": args.max_tokens or None, "temperature": bench.REAL_TEMP, "top_p": bench.REAL_TOP_P,
            "warmup": args.warmup, "server_cmd_a": cmd_fn(args.a, args.port), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    records, runs = [], []
    result = {"meta": meta, "runs": runs, "records": records}

    def save():
        tmp = out + ".tmp"
        json.dump(result, open(tmp, "w"), indent=1)
        os.replace(tmp, out)

    t_start = time.time()
    try:
        for idx, side in enumerate(order):
            serve, env = sides[side]
            logpath = os.path.join(args.out_dir, f"ab-{args.tag}.{idx:02d}{side}.server.log")
            run = {"index": idx, "side": side, "log": logpath}
            runs.append(run)
            p, load_s = start_server(serve, env, args.port, logpath, args.start_timeout, cmd_fn)
            run["load_s"] = load_s
            try:
                if not args.no_gpu_tools and shutil.which("lact"):   # memory profile, as bench.py does
                    subprocess.run(["lact", "cli", "profile", "set", bench.PROFILE], capture_output=True, timeout=20)
                time.sleep(args.settle)
                for w in range(args.warmup):
                    k0 = args.prompts[0]
                    bench.real_stream_speed(bench.REAL[k0][0], args.max_tokens or bench.REAL[k0][1], 1_000_000 + w,
                                            timeout=args.request_timeout)
                run["gpu"] = gpu_state(not args.no_gpu_tools)
                mine = []
                if agent:
                    seeds = args.seed_list
                    if args.workload == "agent2":   # group by history: one full prefill per history and run
                        seeds = sorted(seeds, key=lambda s: ((s - 1) % 3, s))
                    for seed in seeds:
                        try:
                            if args.workload == "agent2":
                                first, recs = bench.agent2_session(seed - 1, args.agent_turns, seed,
                                                                   timeout=args.request_timeout, nothink=args.agent_nothink)
                            else:
                                first, recs = bench.agent_session(args.agent_depth, args.agent_turns, seed,
                                                                  timeout=args.request_timeout,
                                                                  nothink=args.agent_nothink)
                        except Exception as e:
                            if p.poll() is not None:
                                raise RuntimeError(f"server died during run {idx} (log {logpath})")
                            log(f"agent session seed {seed} failed: {type(e).__name__}: {e}")
                            continue
                        run.setdefault("first_prefill_s", []).append(round(first["ttft"], 2))
                        for r in recs:
                            r.update(side=side, run=idx, prompt=f"t{r['turn']}", seed=seed)
                            records.append(r); mine.append(r)
                    plan_iter = []
                else:
                    plan_iter = plan
                for seed, k in plan_iter:
                    prompt, mt = bench.REAL[k]
                    t0 = time.time()
                    try:
                        r = bench.real_stream_speed(prompt, args.max_tokens or mt, seed, timeout=args.request_timeout)
                    except Exception as e:     # one failed request: record it, keep going (the pair drops out)
                        r = {"decode": 0, "tokens": 0, "reasoning": 0, "draft_n": 0, "draft_acc": 0, "path": "",
                             "error": f"{type(e).__name__}: {e}"}
                        if p.poll() is not None:
                            raise RuntimeError(f"server died during run {idx} (log {logpath})")
                    r.update(side=side, run=idx, prompt=k, seed=seed, wall=time.time() - t0)
                    records.append(r); mine.append(r)
                ok = [r for r in mine if r["decode"] > 0]
                run["n"] = len(ok)
                run["errors"] = len(mine) - len(ok)
                run["tok_s"] = side_speed(ok) if ok else 0.0
                if agent and ok:
                    run["turn_wall_med"] = statistics.median(r["wall"] for r in ok)
                run["gpu_after"] = gpu_state(not args.no_gpu_tools)
            finally:
                stop_server(p, args.port)
            run["wall_s"] = time.time() - t_start
            log(f"run {idx + 1}/{len(order)} {side}: {run.get('tok_s', 0):.1f} tok/s over {run.get('n', 0)} requests "
                f"({run.get('errors', 0)} errors), load {load_s:.1f}s, elapsed {run['wall_s']:.0f}s")
            save()
        s, pairs = summarize(records, args.prompts, args.seed_list, args.bootstrap)
        result["summary"], result["pairs"] = s, pairs
        if agent:
            result["agent_wall"] = agent_wall_summary(records, args.bootstrap)
            log("agent turn wall: " + json.dumps(result["agent_wall"]))
        result["wall_s"] = time.time() - t_start
        save()
        if "error" in s:
            log(f"ERROR {s['error']}")
            return 2
        print_report(s, runs, args)
        log(f"wrote {os.path.abspath(out)}  ({result['wall_s']:.0f}s)")
        return 0
    finally:
        kill_all()
        save()
        if lock_fd is not None:
            os.close(lock_fd)


if __name__ == "__main__":
    sys.exit(main())
