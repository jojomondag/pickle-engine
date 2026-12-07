#!/usr/bin/env python3
"""Small-prefill profile at depth: one server, one real_agent prefix, then turns that each append
one tool result of a chosen size, so every turn prefills exactly that delta onto the cached prefix.

  bench/small_prefill.py <serve> [--depth 100000] [--deltas 100,200,400,1000,4096] [--repeats 3]
                         [--port 8116] [--env K=V ...] [--out results/small-prefill-<tag>.json]

The server runs with Fast Friend's flags (bench.server_cmd agent=True) and PICKLE_PREFILL_TIMING
(default 1; 2 adds state/logit hashes for exactness checks). Turns are nothink, max_tokens 8, fixed
seeds, and every turn appends the SAME assistant message and tool result text for a given (delta,
repeat), so two binaries see identical prompts. Prints per delta: prompt_n, the server prompt_ms
and the engine's prefill / first_token split from the log. Does not take the GPU lock (callers
wrap it in flock) and refuses port 8090.
"""
import argparse, json, os, random, re, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("pickle_bench", os.path.join(HERE, "bench.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve")
    ap.add_argument("--depth", type=int, default=100000)
    ap.add_argument("--deltas", default="100,200,400,1000,4096")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--port", type=int, default=8116)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--timing", default="1")
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    if a.port == 8090:
        raise SystemExit("8090 is the live server's port")
    deltas = [int(x) for x in a.deltas.split(",") if x]
    env = bench.server_env({"PICKLE_PREFILL_TIMING": a.timing})
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    log = a.log or f"/tmp/small-prefill-{a.port}.log"
    bench.PORT = a.port
    cmd = bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port, agent=True)
    lf = open(log, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2)
                break
            except Exception:
                if p.poll() is not None:
                    raise SystemExit("server died, see " + log)
                time.sleep(1)
        msgs, _ = bench.agent_history(a.depth, 7)
        bench.AGENT_TEMP = 0.0
        t0 = time.time()
        first, msg = bench.agent_turn(msgs, 1, max_tokens=8, nothink=True)
        print(f"prefix: prompt_n={first['prompt_n']} prompt_ms={first['prompt_ms']:.0f} ({time.time() - t0:.1f}s)",
              flush=True)
        rng = random.Random(11)
        recs = []
        i = 0
        for r in range(a.repeats):
            for d in deltas:
                i += 1
                call = {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_sp{i}", "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": f"make test{i}"})}}]}
                res = {"role": "tool", "tool_call_id": f"call_sp{i}",
                       "content": bench._agent_tool_result(rng, "bash", int(d * 3.0))}
                msgs = msgs + [call, res]
                n0 = sum(1 for _ in open(log))
                rec, _ = bench.agent_turn(msgs, 100 + i, max_tokens=8, nothink=True)
                time.sleep(0.05)
                lines = open(log).read().splitlines()[n0:]
                pt = [l for l in lines if "prefilltime" in l]
                ph = [l for l in lines if "prefillhash" in l]
                ct = [l for l in lines if "chunktime" in l]
                g = lambda key, l: float(re.search(key + r"=([0-9.]+)", l).group(1)) if l and re.search(key + r"=([0-9.]+)", l) else None
                e = pt[-1] if pt else ""
                rec.update(delta_target=d, repeat=r, delta=g("delta", e), reused=g("reused", e),
                           begin_to_prefill=g("begin_to_prefill", e), prefill=g("prefill", e),
                           pre_first=g("pre_first", e), first_token=g("first_token", e),
                           chunks=[{k: g(k, l) for k in ("p0", "T", "entry_sync", "gather", "enqueue", "gpu_wait", "hook", "total")}
                                   for l in ct],
                           hash=(re.search(r"state=(\w+) logits=(\w+) anchor=(\d+)", ph[-1]).groups() if ph else None))
                recs.append(rec)
                print(f"d={d:5d} prompt_n={rec['prompt_n']:5d} reused={rec['reused']} prompt_ms={rec['prompt_ms']:7.2f} "
                      f"prefill={rec['prefill']} first={rec['first_token']} wall={rec['wall']*1000:.1f} "
                      f"chunks={[(c['T'], c['total']) for c in rec['chunks']]} hash={rec['hash']} path={rec['path']}",
                      flush=True)
        print("== median per delta (ms): prompt_ms / engine prefill / first_token / wall")
        for d in deltas:
            rs = [x for x in recs if x["delta_target"] == d]
            m = lambda k: statistics.median(x[k] for x in rs if x.get(k) is not None)
            print(f"  {d:5d}: n={m('prompt_n'):.0f} prompt_ms={m('prompt_ms'):.2f} prefill={m('prefill'):.2f} "
                  f"first={m('first_token'):.2f} wall={m('wall')*1000:.1f}")
        if a.out:
            json.dump({"cmd": cmd, "env": a.env, "depth": a.depth, "prefix": first, "turns": recs}, open(a.out, "w"), indent=1)
    finally:
        try:
            os.killpg(p.pid, 15)
            p.wait(30)
        except Exception:
            os.killpg(p.pid, 9)


if __name__ == "__main__":
    main()
