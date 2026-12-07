#!/usr/bin/env python3
"""Per-turn span table for the real_agent2 workload (iter33-turn-fixed).

Input: a bench.py result JSON (run with PICKLE_REAL_AGENT2=1, PICKLE_TURN_TS=1, PICKLE_TURN_PROF=1) and its
<json>.server.log. The server prints "turnts <name> <epoch_us>" at each stage boundary; the client (bench.py
agent_turn) records time.time() at its own boundaries in rec["ts"]. Requests are serial, so the i-th h_begin block of
the log belongs to the i-th client record. The spans telescope: they add up to the client turn wall exactly.

  tools/turn_spans.py results/bench-TAG.json [--json out.json]
"""
import json, re, statistics, sys

SPANS = [  # (name, start stamp, end stamp, side)
    ("client json encode", "c_t0", "c_json", "client"),
    ("send + HTTP receive (to handler)", "c_json", "h_begin", "client+server"),
    ("server JSON parse", "h_begin", "h_json", "server"),
    ("request build/validate", "h_json", "h_req", "server"),
    ("prepare (render + tokenise)", "h_req", "h_prep", "server"),
    ("handler -> stream provider", "h_prep", "h_prov", "server"),
    ("SSE start chunk", "h_prov", "h_run0", "server"),
    ("queue -> engine thread", "h_run0", "e_begin", "server"),
    ("session reuse (lcp, restore)", "e_begin", "e_reuse", "server"),
    ("prefill + first token (prompt_ms)", "e_reuse", "e_first", "server-gpu"),
    ("feed first token + first snapshot", "e_first", "e_dec0", "server"),
    ("decode loop (predicted_ms)", "e_dec0", "e_dec1", "server-gpu"),
    ("post-decode (tool parse, stats)", "e_dec1", "e_fin", "server"),
    ("engine finish -> HTTP thread", "e_fin", "h_run1", "server"),
    ("terminal chunks encode+write", "h_run1", "h_term1", "server"),
    ("last bytes -> client done", "h_term1", "c_t1", "client"),
]


def blocks(log):
    out, cur = [], None
    for line in open(log, errors="replace"):
        m = re.search(r"turnts (\w+) (\d+)", line)
        if m:
            name, t = m.group(1), int(m.group(2)) / 1e6
            if name == "h_begin":
                cur = {}
                out.append(cur)
            if cur is None:
                continue
            if name == "h_delta":
                cur.setdefault("h_delta1", t)
                cur["h_deltaN"] = t
            else:
                cur.setdefault(name, t)
            continue
        m = re.search(r"turnprof http body=(\d+)B json=([\d.]+) request=([\d.]+) prepare=([\d.]+) "
                      r"\(render=([\d.]+) tokenize=([\d.]+)\)", line)
        if m and cur is not None:
            cur["render_ms"], cur["tokenize_ms"] = float(m.group(5)), float(m.group(6))
    return out


def main():
    f = sys.argv[1]
    d = json.load(open(f))
    d = d.get("pickle", d)
    recs = []
    for pre in ("real_agent2", "real_agent2_nothink"):
        for k in range(3):
            turns = d.get(f"{pre}_s{k}_turns")
            if turns:
                for i, r in enumerate(turns):
                    recs.append((pre, k, i, r))
    bl = blocks(f + ".server.log")
    if len(bl) != len(recs):
        sys.exit(f"mismatch: {len(bl)} request blocks in the log, {len(recs)} client records")
    rows = {}   # depth index -> list of span dicts (scored turns only, i >= 1)
    for (pre, k, i, r), b in zip(recs, bl):
        if i == 0:
            continue
        st = dict(b, **r["ts"])
        sp = {}
        for name, a, z, _ in SPANS:
            sp[name] = (st[z] - st[a]) * 1000 if a in st and z in st else float("nan")
        sp["wall"] = (st["c_t1"] - st["c_t0"]) * 1000
        sp["bench fixed_ms"] = r["fixed_ms"]
        sp["render_ms"] = b.get("render_ms", float("nan"))
        sp["tokenize_ms"] = b.get("tokenize_ms", float("nan"))
        sp["prompt_ms (server timings)"] = r["prompt_ms"]
        sp["predicted_ms (server timings)"] = r["predicted_ms"]
        rows.setdefault(k, []).append(sp)
    names = [s[0] for s in SPANS] + ["wall", "bench fixed_ms", "render_ms", "tokenize_ms",
                                     "prompt_ms (server timings)", "predicted_ms (server timings)"]
    med = {k: {n: statistics.median(x[n] for x in v) for n in names} for k, v in rows.items()}
    depth = {0: "75K", 1: "120K", 2: "165K"}
    allr = [x for v in rows.values() for x in v]
    medall = {n: statistics.median(x[n] for x in allr) for n in names}
    meanall = {n: statistics.fmean(x[n] for x in allr) for n in names}
    print(f"{'span':38s} " + " ".join(f"{depth[k]:>8s}" for k in sorted(med)) + "   all-med  all-mean  share(mean)")
    for n in names:
        share = meanall[n] / meanall["wall"] * 100 if n in [s[0] for s in SPANS] else float("nan")
        print(f"{n:38s} " + " ".join(f"{med[k][n]:8.2f}" for k in sorted(med)) +
              f"  {medall[n]:8.2f}  {meanall[n]:8.2f}  {share:6.1f} %")
    sums = sum(meanall[s[0]] for s in SPANS)
    print(f"sum of span means {sums:.2f} ms vs mean wall {meanall['wall']:.2f} ms ({len(allr)} turns)")
    if "--json" in sys.argv:
        json.dump({"per_depth_median": {depth[k]: v for k, v in med.items()}, "all_median": medall,
                   "all_mean": meanall, "turns": len(allr)}, open(sys.argv[sys.argv.index("--json") + 1], "w"),
                  indent=1)


if __name__ == "__main__":
    main()
