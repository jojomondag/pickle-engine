#!/usr/bin/env python3
"""Replays consecutive recorded Fast Friend turns in their real order and reports where wall time goes.

  bench/real_replay.py extract SESSION.jsonl OUT.jsonl [--last N]   (CPU; private data: keep OUT in ~/scratch)
  bench/real_replay.py run PROMPTS.jsonl OUT.json --serve BIN       (GPU, one server, ctx 262144)

run sends every turn's request (recorded history, generic tool schemas) the way pi sends Fast Friend's
(reasoning_effort none, T 0.7, top_p 0.8, top_k 20), in order, so the conversation cache behaves as in
real use, then the bench's real_* prompts (bench.py settings) for comparison. It parses the server's
per-request line (prompt, reused, completion, reasoning, ttft, prefill, decode, spec accepted/drafted,
total) and prints the wall-time split and decode/acceptance per output kind.
"""
import argparse, json, os, re, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dry_replay import to_openai, start_server, stop_server, post, tool_schema  # noqa: E402
import dry_replay  # noqa: E402

REAL = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "reasoning_effort": "none"}
LINE = re.compile(r"done prompt=(\d+) reused=(\d+) completion=(\d+) reasoning=(\d+) tool_calls=(\d+) "
                  r"ttft=([\d.]+)s prefill=([\d.]+)s decode=([\d.]+) tok/s spec=(\d+)/(\d+) total=([\d.]+)s")


def extract(a):
    rows = [json.loads(line) for line in open(a.session)]
    by_id = {r.get("id"): r for r in rows if r.get("id")}
    system = next((r for r in rows if (r.get("message") or {}).get("role") == "system"), None)
    sys_text = ""
    if system:
        m = system["message"]
        sys_text = m.get("content") or "\n\n".join(v for v in (m.get("sections") or {}).values() if isinstance(v, str))
    turns = [r for r in rows if (r.get("message") or {}).get("role") == "assistant"
             and r["message"].get("provider") == "pickleengine"]
    out = []
    for r in (turns[a.start:a.start + a.last] if a.start is not None else turns[-a.last:]):
        chain, cur, tools = [], by_id.get(r.get("parentId")), set()
        while cur is not None:
            if cur.get("type") == "compaction":
                chain.append({"role": "user", "content": "Summary of the conversation so far:\n" + cur.get("summary", "")})
                break
            if cur.get("type") == "message":
                msg = to_openai(cur)
                if msg is not None and msg["role"] != "system":
                    chain.append(msg)
                    for c in msg.get("tool_calls", []):
                        tools.add(c["function"]["name"])
            cur = by_id.get(cur.get("parentId"))
        chain.reverse()
        u = r["message"].get("usage") or {}
        out.append({"messages": ([{"role": "system", "content": sys_text}] if sys_text else []) + chain,
                    "tools": sorted(tools | {"read", "bash", "edit", "write"}),
                    "recorded": {"input": u.get("input"), "cacheRead": u.get("cacheRead"), "output": u.get("output"),
                                 "reasoning": u.get("reasoning"), "durationMs": r["message"].get("durationMs")}})
    with open(a.out, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    print(f"wrote {len(out)} turns")


def parse_log(path, start):
    lines = open(path).read().splitlines()[start:]
    return [dict(zip("prompt reused completion reasoning tool_calls ttft prefill decode acc drafted total".split(),
                     [float(v) for v in m.groups()])) for m in map(LINE.search, lines) if m]


def summary(recs, label):
    if not recs:
        return {}
    tot = sum(r["total"] for r in recs)
    pre = sum(r["prefill"] for r in recs)
    ttft_over = sum(max(0.0, r["ttft"] - r["prefill"]) for r in recs)
    dec = sum(max(0.0, r["total"] - r["ttft"]) for r in recs)
    med = lambda k: statistics.median(r[k] for r in recs)  # noqa: E731
    d = {"label": label, "requests": len(recs), "total_s": round(tot, 1),
         "prefill_share": round(pre / tot, 3), "ttft_overhead_share": round(ttft_over / tot, 3), "decode_share": round(dec / tot, 3),
         "prompt_median": med("prompt"), "uncached_median": statistics.median(r["prompt"] - r["reused"] for r in recs),
         "uncached_total": sum(r["prompt"] - r["reused"] for r in recs),
         "completion_median": med("completion"), "reasoning_median": med("reasoning"),
         "ttft_median": round(med("ttft"), 3), "decode_tok_s_median": round(med("decode"), 1),
         "decode_tok_s_weighted": round(sum(r["completion"] for r in recs) / max(dec, 1e-9), 1),
         "acceptance": round(sum(r["acc"] for r in recs) / max(1, sum(r["drafted"] for r in recs)), 3)}
    print(json.dumps(d))
    return d


def run(a):
    import bench as bb
    prompts = [json.loads(line) for line in open(a.prompts)]
    log = a.out + ".server.log"
    p = start_server(a.serve, {"PICKLE_LOOP_GUARD": "1"}, log)
    groups = {}
    try:
        n0 = len(open(log).read().splitlines())
        kinds = []
        for i, item in enumerate(prompts):
            body = dict(REAL, model="qwen4-35b-a3b", messages=item["messages"], max_tokens=a.max_tokens, seed=i + 1,
                        tools=[tool_schema(n) for n in item["tools"]])
            try:
                r = post(body)
                msg = r["choices"][0]["message"]
                kinds.append("tool" if msg.get("tool_calls") else "text")
            except Exception as e:  # noqa: BLE001
                kinds.append("error")
                print("error", str(e)[:200])
            print(f"[{i + 1}/{len(prompts)}]", flush=True)
        time.sleep(1)
        agent = parse_log(log, n0)
        groups["agent"] = summary(agent, "recorded agent turns, real settings")
        groups["agent_tool"] = summary([r for r in agent if r["tool_calls"] > 0],
                                       "agent turns that end in a tool call")
        n1 = len(open(log).read().splitlines())
        for k, (prompt, mt) in bb.REAL.items():
            post({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt,
                  "temperature": bb.REAL_TEMP, "top_p": bb.REAL_TOP_P, "seed": 1, "enable_thinking": True})
        groups["bench_real"] = summary(parse_log(log, n1), "bench.py real_* prompts (thinking on, T0.7 top_p0.95)")
    finally:
        stop_server(p)
    json.dump(groups, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("session")
    e.add_argument("out")
    e.add_argument("--last", type=int, default=40)
    e.add_argument("--start", type=int, default=None)
    r = sub.add_parser("run")
    r.add_argument("prompts")
    r.add_argument("out")
    r.add_argument("--serve", required=True)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--ctx", type=int, default=262144)
    a = ap.parse_args()
    if a.cmd == "run":
        dry_replay.CTX = a.ctx
        run(a)
    else:
        extract(a)


if __name__ == "__main__":
    main()
