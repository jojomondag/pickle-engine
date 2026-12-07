#!/usr/bin/env python3
"""Does greedy (temperature 0) text depend on the verify width? (sup-greedy-width)

  bench/greedy-width.py --serve build/apps/qwengine-serve --tag gw1 \
      --config k0:PICKLE_SPEC_K=0 --config k7:PICKLE_SPEC_K=7 --config auto: [--probe] [--no-lock]

Each --config NAME:K=V[,K=V...] starts one fresh server (the bench's server command, port 8098 by default)
and sends the greedy bench prompts (chat, svg, codegen, prose, chat again as the 5th request, QA 20, code 5,
svg again), temperature 0, no thinking, exactly like bench.py's ask/stream_speed bodies. --probe sets
PICKLE_GREEDY_PROBE=1: the server logs, per generated position, the width of the pass that produced it, the
chosen token and the full lm_head's top-2 (ids and logits). Writes results/gw-<tag>.json (texts per config)
and results/gw-<tag>.<name>.server.log. Compare with bench/greedy-width-report.py.
"""
import argparse, fcntl, hashlib, importlib.util, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ab_real", os.path.join(HERE, "ab-real.py"))
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)
bench = ab.bench


def prompts():
    out = [("chat", bench.SPEED["chat"][0], bench.SPEED["chat"][1]),
           ("svg", bench.SPEED["svg"][0], bench.SPEED["svg"][1]),
           ("codegen", bench.SPEED["codegen"][0], bench.SPEED["codegen"][1]),
           ("prose", bench.SPEED["prose"][0], bench.SPEED["prose"][1]),
           ("chat#5", bench.SPEED["chat"][0], bench.SPEED["chat"][1])]
    out += [(f"qa{i:02d}", q, 300) for i, (q, _) in enumerate(bench.QA)]
    out += [(f"code{i}", q, 800) for i, (q, _) in enumerate(bench.CODE)]
    out.append(("svg#last", bench.SPEED["svg"][0], bench.SPEED["svg"][1]))
    if os.environ.get("GW_AGENT", "0") != "0":
        # the real_agent shape at temperature 0: a ~12K-token tool-call history, thinking on
        msgs, _ = bench.agent_history(int(os.environ.get("GW_AGENT_DEPTH", "12000")))
        out.append(("agent", msgs, 600))
    if os.environ.get("GW_TERM", "0") != "0":
        # the gate's greedy termination prompts (tests/gate/term.json)
        term = json.load(open(os.path.join(HERE, "..", "tests", "gate", "term.json")))
        out += [(f"term{i:02d}", q, term["cap"]) for i, q in enumerate(term["prompts"])]
    depths = [int(d) for d in os.environ.get("GW_DEPTHS", "").split(",") if d]
    for d in depths:
        # deep tool-call histories (split-K attention past 704 keys, sparse blocks past 2048)
        msgs, _ = bench.agent_history(d)
        out.append((f"agent{d // 1000}k", msgs, 300))
    if depths:
        msgs, _ = bench.agent_history(depths[-1])
        out.append((f"agent{depths[-1] // 1000}k#again", msgs, 300))
    return out


def ask(port, q, mt):
    bench.PORT = port
    if isinstance(q, list):   # agent: tool-call history, thinking on
        body = {"model": "qwen4-35b-a3b", "messages": q, "tools": bench.AGENT_TOOLS, "max_tokens": mt,
                "temperature": 0}
    else:
        body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": q}], "max_tokens": mt,
                "temperature": 0, "enable_thinking": False}
    d = json.load(bench.post(body, timeout=300))
    m = d["choices"][0]["message"]
    calls = [{"name": c.get("function", {}).get("name"), "arguments": c.get("function", {}).get("arguments")}
             for c in (m.get("tool_calls") or [])]   # the server draws tool-call ids at random: compare without them
    text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "") + json.dumps(calls)
    if not isinstance(q, list):
        text = m.get("content") or ""
    return text, d.get("usage", {}).get("completion_tokens", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True)
    ap.add_argument("--config", action="append", required=True, metavar="NAME:K=V,K=V")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="added to every config")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--only", default="", help="comma list of prompt names (default all)")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--tag", default=time.strftime("%m%d-%H%M"))
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results"))
    args = ap.parse_args()
    if not args.no_lock:
        fd = os.open(os.path.expanduser("~/.pickle-gpu.lock"), os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
    stem = bench.PACKS["pickle"]
    plist = prompts()
    if args.only:
        keep = set(args.only.split(","))
        plist = [p for p in plist if p[0] in keep]
    out = {"prompts": [p[0] for p in plist], "configs": {}}
    for c in args.config:
        name, _, kvs = c.partition(":")
        env = dict(kv.split("=", 1) for kv in args.env)
        env.update(dict(kv.split("=", 1) for kv in kvs.split(",") if kv))
        if args.probe:
            env["PICKLE_GREEDY_PROBE"] = "1"
        logpath = os.path.join(args.out_dir, f"gw-{args.tag}.{name}.server.log")
        p, load_s = ab.start_server(args.serve, env, args.port, logpath, 300,
                                    lambda s, port: bench.server_cmd(s, stem, port, agent=bool(os.environ.get("GW_DEPTHS"))))
        rows = {}
        t0 = time.time()
        try:
            time.sleep(1)
            for pname, q, mt in plist:
                text, n = ask(args.port, q, mt)
                rows[pname] = {"text": text, "tokens": n, "sha": hashlib.sha1(text.encode()).hexdigest()[:12]}
        finally:
            ab.stop_server(p, args.port)
        out["configs"][name] = {"env": env, "rows": rows, "seconds": round(time.time() - t0, 1)}
        print(name, f"{time.time() - t0:.0f}s", " ".join(f"{k}:{v['sha'][:6]}" for k, v in rows.items()),
              flush=True)
    names = list(out["configs"])
    ref = names[0]
    for nm in names[1:]:
        diff = [k for k in out["prompts"] if out["configs"][nm]["rows"][k]["sha"] != out["configs"][ref]["rows"][k]["sha"]]
        print(f"{nm} vs {ref}: {len(diff)}/{len(out['prompts'])} differ: {','.join(diff)}")
    json.dump(out, open(os.path.join(args.out_dir, f"gw-{args.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
