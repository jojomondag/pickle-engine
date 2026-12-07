#!/usr/bin/env python3
"""PICKLE_FORCED_DRAFT check: the same agent session (bench.py real_agent turns) under one serve binary with the
switch off and on, one fresh server each, in one GPU job. Reports per mode: decode tok/s (server timings),
drafted/accepted tokens, tokens/round from the server log's spec stats, and whether every turn's output (content,
reasoning, tool calls) is identical to the first mode's. Greedy (--temp 0) is the losslessness check.
usage: bench/forced_draft_check.py <serve> [--modes 0,1,2] [--depth 20000] [--turns 8] [--temp 0] [--nothink]
Run under `flock ~/.pickle-gpu.lock`."""
import argparse, json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("serve")
ap.add_argument("--modes", default="0,1,2")
ap.add_argument("--depth", type=int, default=20000)
ap.add_argument("--turns", type=int, default=8)
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--nothink", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--port", type=int, default=8095)
ap.add_argument("--out", default="results/forced-check")
a = ap.parse_args()
bench.PORT = a.port
bench.AGENT_TEMP = a.temp


def session():
    msgs, _ = bench.agent_history(a.depth, 7)
    import random
    rng = random.Random(a.seed)
    first, msg = bench.agent_turn(msgs, a.seed, nothink=a.nothink)
    outs, recs = [], []
    for t in range(a.turns):
        msgs = msgs + [msg]
        if msg.get("tool_calls"):
            tc = msg["tool_calls"][0]
            name = tc["function"]["name"] if tc["function"]["name"] in {"read", "bash", "grep", "edit", "ls", "write"} else "bash"
            msgs.append({"role": "tool", "tool_call_id": tc["id"],
                         "content": bench._agent_tool_result(rng, name, rng.choice([300, 450, 600]))})
        else:
            msgs.append({"role": "user", "content": "Continue with the next step. " +
                         bench._agent_tool_result(rng, "bash", rng.choice([300, 450, 600]))})
        rec, msg = bench.agent_turn(msgs, a.seed * 1000 + t + 1, nothink=a.nothink)
        recs.append(rec)
        outs.append(json.dumps({k: msg.get(k) for k in ("content", "reasoning_content")} |
                               {"calls": [(c["function"]["name"], c["function"]["arguments"])
                                          for c in msg.get("tool_calls") or []]}, sort_keys=True))
    return recs, outs


res = {}
for mode in a.modes.split(","):
    # mode "M" or "M:K=V:K=V" (extra server env, e.g. 0:PICKLE_SPEC_K=4)
    base, *kv = mode.split(":")
    extra = dict(x.split("=", 1) for x in kv)
    env = bench.server_env({"PICKLE_SPEC_STATS": "1", **extra, **({"PICKLE_FORCED_DRAFT": base} if base != "0" else {})})
    logp = f"{a.out}.m{mode.replace(':', '_').replace('=', '')}.server.log"
    log = open(logp, "w")
    p = subprocess.Popen(bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port, agent=True), stdout=log, stderr=log,
                         env=env, start_new_session=True)
    try:
        if not bench.wait_loaded(p):
            print(f"mode {mode}: server did not load (see {logp})"); sys.exit(1)
        t0 = time.time()
        recs, outs = session()
        wall = time.time() - t0
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
    txt = open(logp, errors="replace").read()
    # spec stats lines of the scored turns: "| T=w n=N Xus acc a0 a1 ..." -> rounds and committed tokens
    rounds = tokens = 0
    lines = re.findall(r"spec stats(.*)", txt)[-a.turns:]
    for line in lines:
        for m in re.finditer(r"T=(\d+) n=(\d+) \d+us acc((?: \d+)+)", line):
            accs = [int(x) for x in m.group(3).split()]
            rounds += int(m.group(2))
            tokens += sum((i + 1) * c for i, c in enumerate(accs))
    fd = re.findall(r"forced draft: rounds (\d+) forced tokens (\d+) extended rounds (\d+)", txt)[-a.turns:]
    tok = sum(max(0, r["tokens"] - 1) for r in recs); dec = sum(r["predicted_ms"] for r in recs) / 1000
    dn = sum(r["draft_n"] for r in recs); da = sum(r["draft_acc"] for r in recs)
    res[mode] = {"outs": outs, "decode_tok_s": tok / dec if dec else 0, "tokens": sum(r["tokens"] for r in recs),
                 "decode_s": dec, "draft_n": dn, "draft_acc": da, "rounds": rounds, "round_tokens": tokens,
                 "tok_per_round": tokens / rounds if rounds else 0, "think_turns": sum(r["reasoning"] > 0 for r in recs),
                 "forced": [tuple(map(int, x)) for x in fd], "wall": wall}
    same = sum(x == y for x, y in zip(outs, res[a.modes.split(",")[0]]["outs"]))
    r = res[mode]
    print(f"mode {mode}: decode {r['decode_tok_s']:.1f} tok/s over {r['tokens']} tokens, tokens/round {r['tok_per_round']:.3f} "
          f"({r['rounds']} rounds), drafted {dn} accepted {da}, think turns {r['think_turns']}, "
          f"forced rounds/tokens/extended {[sum(x[i] for x in r['forced']) for i in range(3)]}, "
          f"identical to mode {a.modes.split(',')[0]}: {same}/{len(outs)}, wall {wall:.0f}s", flush=True)
json.dump(res, open(a.out + ".json", "w"), indent=1)
