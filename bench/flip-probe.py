#!/usr/bin/env python3
"""Does a fresh server sample the same token path as the last one? (the "flip" of iter28 W2 / A/A).

  bench/flip-probe.py --serve build/apps/qwengine-serve --servers 6 [--env K=V ...] --tag fp1

Starts N fresh servers one after another (port 8097 by default, the bench's server command, the
GPU lock unless --no-lock) and sends each the same short request list (default: the ab-real warmup
request twice, then real_code seed 1, all sampled with thinking like bench.py's real). Logs every
request's token-path hash, drafts and accepted drafts, and with PICKLE_SPEC_STATS=2 the server log
holds the per-round width trace. A server whose path for request i differs from the majority's
"flipped" at i. Writes results/flip-<tag>.json + results/flip-<tag>.<n>.server.log.
"""
import argparse, collections, fcntl, importlib.util, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ab_real", os.path.join(HERE, "ab-real.py"))
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)
bench = ab.bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True)
    ap.add_argument("--servers", type=int, default=6)
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--requests", default="real_chat:1000000,real_chat:1000000,real_code:1",
                    help="comma list of prompt:seed (prompt 'g' + key = greedy)")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--prefix", default="", help="command prefix for the server, e.g. 'setarch -R'")
    ap.add_argument("--temp", type=float, default=None, help="override the sampling temperature (0 = greedy)")
    ap.add_argument("--tag", default=time.strftime("%m%d-%H%M"))
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results"))
    args = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in args.env)
    env.setdefault("PICKLE_SPEC_STATS", "2")
    reqs = [(r.split(":")[0], int(r.split(":")[1])) for r in args.requests.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.no_lock:
        fd = os.open(os.path.expanduser("~/.pickle-gpu.lock"), os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
    bench.PORT = args.port
    if args.temp is not None:
        bench.REAL_TEMP = args.temp
    stem = bench.PACKS["pickle"]
    out = {"env": env, "prefix": args.prefix, "requests": reqs, "servers": []}
    for n in range(args.servers):
        logpath = os.path.join(args.out_dir, f"flip-{args.tag}.{n:02d}.server.log")
        p, _ = ab.start_server(args.serve, env, args.port, logpath, 300,
                               lambda s, port: args.prefix.split() + bench.server_cmd(s, stem, port))
        rows = []
        try:
            time.sleep(2)
            for k, seed in reqs:
                prompt, mt = bench.REAL[k]
                r = bench.real_stream_speed(prompt, args.max_tokens or mt, seed, timeout=120)
                rows.append({kk: r[kk] for kk in ("path", "text", "tokens", "reasoning", "draft_n", "draft_acc", "decode")})
        finally:
            ab.stop_server(p, args.port)
        out["servers"].append(rows)
        print(n, " ".join(f"{r['text'][:8]}:{r['path'][:8]}/{r['draft_acc']}/{r['draft_n']}/{r['decode']:.0f}" for r in rows), flush=True)
    for i in range(len(reqs)):
        c = collections.Counter(s[i]["path"] for s in out["servers"])
        t = collections.Counter(s[i]["text"] for s in out["servers"])
        print(f"request {i}: {len(c)} distinct paths, majority {c.most_common(1)[0][1]}/{args.servers}; "
              f"{len(t)} distinct texts")
    json.dump(out, open(os.path.join(args.out_dir, f"flip-{args.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
