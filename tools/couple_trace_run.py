#!/usr/bin/env python3
"""Run bench.py's real_* requests (T 0.7, top_p 0.95, thinking) against one qwengine-serve with
PICKLE_COUPLE_TRACE=<out> set, so the server dumps per verify round the draft distributions q and
the target's filtered distributions p. Analyse with tools/couple_sim.py.
usage: couple_trace_run.py <qwengine-serve> <trace.bin> [--seeds N] [--max-tokens M] [--env K=V ...]
Run it under `flock ~/.pickle-gpu.lock` with the live :8090 server stopped."""
import argparse, os, subprocess, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import bench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("serve"); ap.add_argument("trace")
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--seed-base", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=0)
ap.add_argument("--port", type=int, default=8097)
ap.add_argument("--env", action="append", default=[])
a = ap.parse_args()
bench.PORT = a.port
if os.path.exists(a.trace):
    os.remove(a.trace)
extra = {"PICKLE_COUPLE_TRACE": os.path.abspath(a.trace)}
for kv in a.env:
    k, v = kv.split("=", 1); extra[k] = v
log = open(a.trace + ".server.log", "w")
p = subprocess.Popen(bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port), stdout=log, stderr=log,
                     env=bench.server_env(extra), start_new_session=True)
out = []
try:
    if not bench.wait_loaded(p):
        sys.exit("server did not load")
    time.sleep(2)
    for seed in range(a.seed_base, a.seed_base + a.seeds):
        for key, (prompt, mt) in bench.REAL.items():
            r = bench.real_stream_speed(prompt, a.max_tokens or mt, seed)
            r.update(prompt=key, seed=seed); out.append(r)
            print(json.dumps(r), flush=True)
finally:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()
json.dump(out, open(a.trace + ".runs.json", "w"), indent=1)
