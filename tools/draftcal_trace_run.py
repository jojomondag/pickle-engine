#!/usr/bin/env python3
"""Record PICKLE_COUPLE_TRACE round traces for drafter calibration (tools/draftcal_fit.py).
One qwengine-serve with PICKLE_COUPLE_TRACE=<trace> set; after every request the trace file's size is
written to <trace>.idx.json, so each byte range maps to exactly one request (workload, seed, turn).
  real : bench.py REAL prompts (T 0.7, top_p 0.95, thinking), seeds seed_base..seed_base+seeds-1
  agent: bench.py real_agent sessions (T 0.7, top_p 0.8), think and nothink, one session per seed
usage: draftcal_trace_run.py <qwengine-serve> <trace.bin> --mode real|agent [--seeds N] [--seed-base S]
       [--depth D] [--turns T] [--env K=V ...]
Run it under `flock ~/.pickle-gpu.lock`."""
import argparse, json, os, random, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import bench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("serve"); ap.add_argument("trace")
ap.add_argument("--mode", choices=["real", "agent"], default="real")
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--seed-base", type=int, default=1)
ap.add_argument("--depth", type=int, default=100000)
ap.add_argument("--turns", type=int, default=16)
ap.add_argument("--port", type=int, default=8097)
ap.add_argument("--env", action="append", default=[])
a = ap.parse_args()
bench.PORT = a.port
for f in (a.trace, a.trace + ".idx.json"):
    if os.path.exists(f):
        os.remove(f)
extra = {"PICKLE_COUPLE_TRACE": os.path.abspath(a.trace)}
for kv in a.env:
    k, v = kv.split("=", 1); extra[k] = v
log = open(a.trace + ".server.log", "w")
p = subprocess.Popen(bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port, agent=a.mode == "agent"),
                     stdout=log, stderr=log, env=bench.server_env(extra), start_new_session=True)
idx = []


def size():
    return os.path.getsize(a.trace) if os.path.exists(a.trace) else 0


def mark(meta, rec):
    meta.update(end=size(), tokens=rec.get("tokens"), draft_n=rec.get("draft_n"), draft_acc=rec.get("draft_acc"),
                decode=rec.get("decode"))
    idx.append(meta)
    print(json.dumps(meta), flush=True)
    json.dump(idx, open(a.trace + ".idx.json", "w"))


try:
    if not bench.wait_loaded(p):
        sys.exit("server did not load")
    time.sleep(2)
    idx.append({"workload": "startup", "start": 0, "end": size()})
    for seed in range(a.seed_base, a.seed_base + a.seeds):
        if a.mode == "real":
            for key, (prompt, mt) in bench.REAL.items():
                st = size()
                r = bench.real_stream_speed(prompt, mt, seed)
                mark({"workload": key, "seed": seed, "start": st}, r)
        else:
            for variant in ("think", "nothink"):
                nothink = variant == "nothink"
                msgs, _ = bench.agent_history(a.depth, 7)
                rng = random.Random(seed)
                st = size()
                rec, msg = bench.agent_turn(msgs, seed, nothink=nothink)
                mark({"workload": f"agent_{variant}", "seed": seed, "turn": 0, "start": st}, rec)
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
                    st = size()
                    rec, msg = bench.agent_turn(msgs, seed * 1000 + t + 1, nothink=nothink)
                    mark({"workload": f"agent_{variant}", "seed": seed, "turn": t + 1, "start": st}, rec)
finally:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()
