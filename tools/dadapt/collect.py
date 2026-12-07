#!/usr/bin/env python3
"""Record teacher-forced draft-adaptation data (PICKLE_DADAPT_DUMP) for bench.py workloads.
usage: collect.py <qwengine-serve> <out-prefix> agent|real [--sessions N] [--turns T] [--depth D] [--seeds S]
agent: N agent sessions (history seed h = 101.., think/nothink alternating), T turns each, depth D tokens.
real : bench.REAL prompts x S seeds (T 0.7, top_p 0.95, thinking).
Writes <out>.bin (engine dump; FST1 markers split turns) and <out>.turns.json (one entry per request, in order).
Run under flock ~/.pickle-gpu.lock. PICKLE_SPEC_K=7: every round verifies all 7 drafts (every emitted token
gets its target p)."""
import argparse, json, os, subprocess, sys, time, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench"))
import bench  # noqa: E402

MIX = [  # extra chat/code prompts (distinct from bench.REAL), for held-out-by-prompt splits
    "Write a Python function that parses an ISO 8601 duration like P3DT4H5M into seconds, with tests.",
    "Explain how a hash map handles collisions, and compare chaining with open addressing.",
    "Write a bash script that finds the ten largest files under a directory and prints them human-readably.",
    "What are the main causes of inflation? Explain for a high-school student.",
    "Implement a thread-safe LRU cache in C++ with get and put, and explain the design.",
    "Summarise the plot of Romeo and Juliet in five sentences, then list three themes.",
    "Write a SQL query that returns, per customer, the month with their highest total order value.",
    "Explain the difference between TCP and UDP and when you would choose each.",
    "Write a JavaScript debounce function and show how to use it on a search input.",
    "How does a refrigerator work? Explain the thermodynamic cycle step by step.",
    "Write a Rust function that reads a CSV file and computes the mean of one numeric column.",
    "Give a short history of the printing press and its effects on Europe.",
    "Write a Python class for a bank account with deposit, withdraw and a transaction log, plus unit tests.",
    "Explain gradient descent and why the learning rate matters, with a small numeric example.",
    "Write a Go HTTP server with one JSON endpoint that returns the current time.",
    "Plan a three-day trip to Rome for someone who likes history and food.",
]

ap = argparse.ArgumentParser()
ap.add_argument("serve"); ap.add_argument("out"); ap.add_argument("kind", choices=["agent", "real", "mix"])
ap.add_argument("--sessions", type=int, default=8); ap.add_argument("--turns", type=int, default=12)
ap.add_argument("--depth", type=int, default=40000); ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--hseed0", type=int, default=101)
ap.add_argument("--speck", default="7", help="PICKLE_SPEC_K ('' = engine's auto policy)")
ap.add_argument("--nodump", action="store_true"); ap.add_argument("--port", type=int, default=8097)
a = ap.parse_args()
bench.PORT = a.port
dump = os.path.abspath(a.out + ".bin")
if os.path.exists(dump):
    os.remove(dump)
extra = {} if a.nodump else {"PICKLE_DADAPT_DUMP": dump}
if a.speck:
    extra["PICKLE_SPEC_K"] = a.speck
env = bench.server_env(extra)
log = open(a.out + ".server.log", "w")
p = subprocess.Popen(bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port, agent=(a.kind == "agent")),
                     stdout=log, stderr=log, env=env, start_new_session=True)
turns = []
try:
    if not bench.wait_loaded(p):
        sys.exit("server did not load")
    time.sleep(2)
    if not a.nodump:
        open(dump, "ab").close(); os.truncate(dump, 0)   # drop the startup warmup's records
    if a.kind == "agent":
        for si in range(a.sessions):
            hs = a.hseed0 + si; nothink = bool(si % 2)
            msgs, _ = bench.agent_history(a.depth, hs)
            rng = random.Random(hs)
            rec, msg = bench.agent_turn(msgs, hs, nothink=nothink)
            turns.append(dict(session=hs, turn=0, nothink=nothink, tokens=rec["tokens"], reasoning=rec["reasoning"]))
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
                rec, msg = bench.agent_turn(msgs, hs * 1000 + t + 1, nothink=nothink)
                turns.append(dict(session=hs, turn=t + 1, nothink=nothink, tokens=rec["tokens"],
                                  reasoning=rec["reasoning"], tool_call=rec["tool_call"],
                                  draft_n=rec["draft_n"], draft_acc=rec["draft_acc"], predicted_ms=rec["predicted_ms"]))
            print(f"session {hs} nothink={nothink} done, tokens {[x['tokens'] for x in turns if x['session'] == hs]}", flush=True)
    else:
        for seed in range(1, a.seeds + 1):
            for key, (prompt, mt) in bench.REAL.items():
                r = bench.real_stream_speed(prompt, mt, seed)
                turns.append(dict(session=key, turn=seed, tokens=r.get("tokens"), reasoning=r.get("reasoning")))
                print(key, seed, r.get("tokens"), flush=True)
    if a.kind == "mix":
        for seed in range(1, a.seeds + 1):
            for key, prompt in enumerate(MIX):
                r = bench.real_stream_speed(prompt, 900, seed)
                turns.append(dict(session=f"mix{key}", turn=seed, tokens=r.get("tokens"), reasoning=r.get("reasoning")))
                print(key, seed, r.get("tokens"), flush=True)
finally:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()
json.dump(turns, open(a.out + ".turns.json", "w"), indent=1)
dn = sum(t.get("draft_n", 0) for t in turns); da = sum(t.get("draft_acc", 0) for t in turns)
print("turns", len(turns), "bytes", os.path.getsize(dump) if os.path.exists(dump) else 0, "draft_n", dn, "draft_acc", da,
      "accept", round(da / dn, 3) if dn else None)
