#!/usr/bin/env python3
"""Greedy text identity with and without a set of engine switches (fixed width recommended:
--env PICKLE_SPEC_K=7). Starts one server per side, asks bench.py SPEED prompts at temperature 0,
prints the sha1 of each answer and whether the two sides agree.
usage: draftcal_greedy_check.py <qwengine-serve> --on K=V [--on K=V ...] [--env K=V ...] [--prompts svg,codegen]"""
import argparse, hashlib, json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import bench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("serve")
ap.add_argument("--on", action="append", default=[])
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--prompts", default="chat,codegen")
ap.add_argument("--max-tokens", type=int, default=600)
ap.add_argument("--port", type=int, default=8098)
a = ap.parse_args()
bench.PORT = a.port
kv = lambda xs: dict(x.split("=", 1) for x in xs)


def side(extra):
    log = open(f"/tmp/draftcal-greedy-{os.getpid()}.log", "w")
    p = subprocess.Popen(bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port), stdout=log, stderr=log,
                         env=bench.server_env(extra), start_new_session=True)
    out = {}
    try:
        if not bench.wait_loaded(p):
            sys.exit("server did not load")
        for key in a.prompts.split(","):
            prompt = bench.SPEED[key][0]
            body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": a.max_tokens, "temperature": 0, "enable_thinking": False}
            txt = json.load(bench.post(body))["choices"][0]["message"]["content"] or ""
            out[key] = (hashlib.sha1(txt.encode()).hexdigest()[:16], len(txt))
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
    return out


base = kv(a.env)
A = side(base)
B = side({**base, **kv(a.on)})
same = all(A[k] == B[k] for k in A)
for k in A:
    print(f"{k}: off {A[k]} on {B[k]} {'IDENTICAL' if A[k] == B[k] else 'DIFFERENT'}")
print("GREEDY IDENTICAL" if same else "GREEDY DIFFERS")
