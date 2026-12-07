#!/usr/bin/env python3
"""Per-round trace of the user's REAL agent turns (recorded Fast Friend sessions), replayed locally.

  bench/real_round_trace.py extract OUTDIR [--per-session 16] [--sessions 2] [--min 100000] [--max 172000]
      CPU. Picks the sessions with the most recorded pickleengine turns whose recorded prompt is in
      [min, max] tokens and writes, per session, N consecutive such turns as chat requests (system prompt,
      the parentId chain of messages, tool schemas rebuilt from the argument names the history used).
      PRIVATE: the output holds the user's session text. Keep OUTDIR outside the repo (default ~/scratch).
  bench/real_round_trace.py run OUTDIR TAG --serve BIN [--variants think,nothink] [--port 8097]
      GPU (wrap in `flock ~/.pickle-gpu.lock timeout 1200`). One server (Fast Friend's flags: ctx 262144,
      snapshots 16, spec auto) with PICKLE_ROUND_TRACE=OUTDIR/TAG-<variant>.trace.jsonl; replays every
      session's turns in order, the way pi sends them (T 0.7, top_p 0.8, top_k 20, NO thinking field =
      variant think; enable_thinking false + reasoning_effort none = variant nothink). The trace holds
      token ids of private text: it stays in OUTDIR. Analyse with tools/round_class.py.
"""
import argparse, glob, json, os, re, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dry_replay import to_openai  # noqa: E402

SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
B = os.path.expanduser("~/Work/basalt-test")
LINE = re.compile(r"done prompt=(\d+) reused=(\d+) completion=(\d+) reasoning=(\d+) tool_calls=(\d+) "
                  r"ttft=([\d.]+)s prefill=([\d.]+)s decode=([\d.]+) tok/s spec=(\d+)/(\d+) total=([\d.]+)s")


def load(path):
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def deep_turns(rows, lo, hi):
    out = []
    for i, r in enumerate(rows):
        m = r.get("message") or {}
        if m.get("role") != "assistant" or m.get("provider") != "pickleengine":
            continue
        u = m.get("usage") or {}
        p = (u.get("input") or 0) + (u.get("cacheRead") or 0)
        if lo <= p <= hi:
            out.append(i)
    return out


def build(rows, r):
    by_id = {x.get("id"): x for x in rows if x.get("id")}
    system = next((x for x in rows if (x.get("message") or {}).get("role") == "system"), None)
    sys_text = ""
    if system:
        m = system["message"]
        sys_text = m.get("content") or "\n\n".join(v for v in (m.get("sections") or {}).values() if isinstance(v, str))
    chain, cur, args = [], by_id.get(r.get("parentId")), {}
    while cur is not None:
        if cur.get("type") == "compaction":
            chain.append({"role": "user", "content": "Summary of the conversation so far:\n" + cur.get("summary", "")})
            break
        if cur.get("type") == "message":
            msg = to_openai(cur)
            if msg is not None and msg["role"] != "system":
                chain.append(msg)
                for c in msg.get("tool_calls", []):
                    try:
                        keys = json.loads(c["function"]["arguments"]).keys()
                    except (ValueError, AttributeError):
                        keys = []
                    args.setdefault(c["function"]["name"], set()).update(keys)
        cur = by_id.get(cur.get("parentId"))
    chain.reverse()
    for n in ("read", "bash", "edit", "write"):
        args.setdefault(n, set())
    tools = [{"type": "function", "function": {"name": n, "description": f"{n} tool", "parameters": {
        "type": "object", "properties": {k: {"type": "string"} for k in sorted(ks)}}}} for n, ks in sorted(args.items())]
    u = r["message"].get("usage") or {}
    return {"messages": ([{"role": "system", "content": sys_text}] if sys_text else []) + chain, "tools": tools,
            "recorded": {"prompt": (u.get("input") or 0) + (u.get("cacheRead") or 0), "output": u.get("output"),
                         "thinks": any(p.get("type") == "thinking" for p in r["message"].get("content") or [])}}


def extract(a):
    os.makedirs(a.outdir, exist_ok=True)
    os.chmod(a.outdir, 0o700)
    cands = []
    for p in glob.glob(os.path.expanduser("~/.pi/agent/sessions/*/*.jsonl")):
        rows = load(p)
        idx = [i for i in deep_turns(rows, a.min, 400000) if str(rows[i].get("timestamp", "")) >= a.since]
        if len(idx) >= a.per_session:
            cands.append((len(idx), p, rows, idx))
    cands.sort(key=lambda c: -c[0])
    # alternate a session whose deep turns mostly think with one whose turns mostly do not, so both shapes are in
    def think_share(c):
        return sum(1 for i in c[3] if any(x.get("type") == "thinking" for x in c[2][i]["message"].get("content") or [])) / len(c[3])
    thinking = [c for c in cands if think_share(c) >= 0.5]
    plain = [c for c in cands if think_share(c) < 0.5]
    picked, meta = [], []
    for k in range(a.sessions):
        pool = (thinking if k % 2 == 0 else plain) or thinking or plain
        if pool:
            picked.append(pool.pop(0))
    for si, (_, p, rows, idx) in enumerate(picked):
        # the rebuilt request is much shorter than the recorded prompt (the server drops earlier turns'
        # thinking, pi's own tool schemas are not recorded): select by the REBUILT size, estimated from the
        # visible content (2.7 chars per token, calibrated on these sessions against the server's count).
        # Default: N consecutive in-range turns from the end of the session (real weighting, incl. polling
        # loops); --spaced: N turns spread evenly over the in-range stretch (in order, so the cache still works).
        def est(x):
            return sum(len(m.get("content") or "") + sum(len(c["function"]["arguments"]) for c in m.get("tool_calls", []))
                       for m in x["messages"]) / 2.7
        built = {}
        if a.spaced:
            inr = []
            for i in idx:
                x = build(rows, rows[i])
                if a.min <= est(x) <= a.max:
                    inr.append((i, x))
            step = max(1, len(inr) // a.per_session)
            built = dict(inr[::step][:a.per_session])
        else:
            for i in reversed(idx):
                x = build(rows, rows[i])
                if a.min <= est(x) <= a.max:
                    built[i] = x
                elif built:
                    break
                if len(built) >= a.per_session:
                    break
        sel = sorted(built)
        with open(os.path.join(a.outdir, f"session{si}.jsonl"), "w") as f:
            for i in sel:
                f.write(json.dumps(built[i]) + "\n")
        th = sum(1 for i in sel if any(x.get("type") == "thinking" for x in rows[i]["message"].get("content") or []))
        meta.append({"session": si, "source": p, "turns": len(sel), "thinking": th,
                     "ts": [str(rows[i].get("timestamp", "")) for i in sel]})
        print(f"session{si}: {len(sel)} turns, {th} recorded with thinking")
    json.dump(meta, open(os.path.join(a.outdir, "sessions.meta.json"), "w"))   # private (source paths, times)


def wait_up(port, p):
    for _ in range(200):
        if p.poll() is not None:
            return False
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3))["data"]:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    return False


def run(a):
    files = sorted(glob.glob(os.path.join(a.outdir, "session*.jsonl")))
    summary = {}
    for variant in a.variants.split(","):
        trace = os.path.join(a.outdir, f"{a.tag}-{variant}.trace.jsonl")
        log = os.path.join(a.outdir, f"{a.tag}-{variant}.server.log")
        if os.path.exists(trace):
            os.remove(trace)
        env = dict(os.environ, PICKLE_LOOP_GUARD="0", PICKLE_DET_WARMUP="1", PICKLE_ROUND_TRACE=trace,
                   PATH=f"{B}/venv/bin:/opt/cuda/bin:" + os.environ["PATH"])
        cmd = [a.serve, "--model-dir", f"{B}/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe", "--dflash-dir",
               f"{B}/ckpt/Qwen4-35B-A3B-Dflash2", "--ctx", "262144", "--prefill-chunk", "4096", "--kv", "k8v8",
               "--spec", "auto", "--snapshots", "16", "--host", "127.0.0.1", "--port", str(a.port)]
        p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
        t0 = time.time()
        try:
            if not wait_up(a.port, p):
                raise SystemExit(f"server did not start, see {log}")
            for fpath in files:
                for i, line in enumerate(open(fpath)):
                    item = json.loads(line)
                    body = dict(SAMPLING, model="qwen4-35b-a3b", messages=item["messages"], tools=item["tools"],
                                max_tokens=a.max_tokens, seed=i + 1)
                    if variant == "nothink":
                        body.update(enable_thinking=False, reasoning_effort="none")
                    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                    try:
                        json.load(urllib.request.urlopen(req, timeout=600))
                    except Exception as e:  # noqa: BLE001
                        print("request error", type(e).__name__, flush=True)
                    print(f"{variant} {os.path.basename(fpath)} turn {i + 1}", flush=True)
        finally:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=60)
            except Exception:  # noqa: BLE001
                os.killpg(p.pid, signal.SIGKILL)
        recs = [m.groups() for m in map(LINE.search, open(log).read().splitlines()) if m]
        summary[variant] = {"requests": len(recs), "wall_s": round(time.time() - t0, 1),
                            "prompt_tokens": [int(r[0]) for r in recs], "completion": [int(r[2]) for r in recs],
                            "reasoning": [int(r[3]) for r in recs], "tool_calls": [int(r[4]) for r in recs],
                            "prefill_s": [float(r[6]) for r in recs], "total_s": [float(r[10]) for r in recs]}
        print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in summary[variant].items()}))
    json.dump(summary, open(os.path.join(a.outdir, f"{a.tag}.summary.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("outdir")
    e.add_argument("--per-session", type=int, default=16)
    e.add_argument("--sessions", type=int, default=2)
    e.add_argument("--min", type=int, default=100000)
    e.add_argument("--max", type=int, default=172000)
    e.add_argument("--spaced", action="store_true")
    e.add_argument("--since", default="", help="only turns recorded at or after this ISO time")
    r = sub.add_parser("run")
    r.add_argument("outdir")
    r.add_argument("tag")
    r.add_argument("--serve", required=True)
    r.add_argument("--variants", default="think,nothink")
    r.add_argument("--port", type=int, default=8097)
    r.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    (run if a.cmd == "run" else extract)(a)


if __name__ == "__main__":
    main()
