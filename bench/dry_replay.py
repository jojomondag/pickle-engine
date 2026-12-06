#!/usr/bin/env python3
"""A/B of the thinking DRY penalty (PICKLE_DRY_THINKING) on recorded agent turns, on a real GPU.

  bench/dry_replay.py extract OUT.jsonl [--loops N] [--clean N]   (CPU; reads ~/.pi/agent/sessions)
  bench/dry_replay.py run PROMPTS.jsonl OUT.json --serve BIN [--env K=V ...] [--seeds 1,2]
  bench/dry_replay.py quality OUT.json --serve BIN [--env K=V ...] [--seeds 1,2]
  bench/dry_replay.py compare A.json B.json

extract  rebuilds the chat request of the N most recent looping thinking turns (the loop guard's
         Thinking rule, bench/loop_guard_corpus.py) and N clean ones of the Qwen engines: system
         prompt, the parentId chain of messages (a compaction becomes its summary), generic tool
         schemas. The prompts are private session data: keep them out of the repo.
run      starts one server (the bench's command line, ctx 65536, loop guard off so a loop runs to
         its end) and replays every prompt with Fast Friend's sampling (T 0.6, top_p 0.95,
         top_k 20, thinking on) for each seed.
quality  bench.py's QA and code tasks with thinking and the same sampling (the gate under the
         settings DRY acts in; bench.py's own gate is greedy, which DRY never touches).
compare  per group: share of replays whose thinking meets the guard's rule, tokens written from
         the loop's start to where the guard would close it, thinking/completion tokens, and
         the quality scores.
"""
import argparse, glob, json, os, re, signal, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from loop_guard_corpus import thinking_trip, units, is_prose, THINKING_WINDOW  # noqa: E402

PORT = 8133
CTX = 65536
SPEC = "auto"
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
PROVIDERS = {"pickleengine", "qwengine"}


# ------------------------------------------------------------------ extract
def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def to_openai(entry):
    m = entry["message"]
    role = m.get("role")
    if role == "user":
        return {"role": "user", "content": text_of(m.get("content"))}
    if role == "assistant":
        parts = m.get("content") or []
        out = {"role": "assistant", "content": text_of(parts)}
        think = "".join(p.get("thinking", "") for p in parts if p.get("type") == "thinking")
        if think:
            out["reasoning_content"] = think
        calls = [{"id": p.get("id", f"call_{i}"), "type": "function",
                  "function": {"name": p.get("name", "tool"), "arguments": json.dumps(p.get("arguments") or {})}}
                 for i, p in enumerate(parts) if p.get("type") == "toolCall"]
        if calls:
            out["tool_calls"] = calls
        return out
    if role == "toolResult":
        return {"role": "tool", "tool_call_id": m.get("toolCallId", ""), "content": text_of(m.get("content"))}
    return None


def extract(a):
    root = os.path.expanduser(a.sessions)
    loops, clean = [], []
    for path in sorted(glob.glob(os.path.join(root, "*", "*.jsonl"))):
        try:
            rows = [json.loads(line) for line in open(path)]
        except (OSError, ValueError):
            continue
        by_id = {r.get("id"): r for r in rows if r.get("id")}
        system = next((r for r in rows if (r.get("message") or {}).get("role") == "system"), None)
        sys_text = ""
        if system:
            m = system["message"]
            sys_text = m.get("content") or "\n\n".join(v for v in (m.get("sections") or {}).values() if isinstance(v, str))
        for r in rows:
            m = r.get("message") or {}
            if m.get("role") != "assistant" or m.get("provider") not in PROVIDERS:
                continue
            think = "".join(p.get("thinking", "") for p in m.get("content") or [] if p.get("type") == "thinking")
            if len(think) < 200:
                continue
            chain, cur, tools = [], by_id.get(r.get("parentId")), set()
            while cur is not None:
                if cur.get("type") == "compaction":
                    chain.append({"role": "user", "content": "Summary of the conversation so far:\n" + cur.get("summary", "")})
                    break
                if cur.get("type") == "message":
                    msg = to_openai(cur)
                    if msg is not None:
                        chain.append(msg)
                        for c in msg.get("tool_calls", []):
                            tools.add(c["function"]["name"])
                cur = by_id.get(cur.get("parentId"))
            chain.reverse()
            if not chain or chain[-1]["role"] not in ("user", "tool"):
                continue
            messages = ([{"role": "system", "content": sys_text}] if sys_text else []) + chain
            size = sum(len(json.dumps(x)) for x in messages)
            if size > a.max_chars:
                continue
            item = {"id": r.get("id"), "ts": r.get("timestamp", ""), "messages": messages,
                    "tools": sorted(tools | {"read", "bash", "edit", "write"}), "recorded_thinking_chars": len(think)}
            (loops if thinking_trip(think) is not None else clean).append(item)
    loops.sort(key=lambda x: x["ts"], reverse=True)
    clean.sort(key=lambda x: x["ts"], reverse=True)
    picked = [dict(x, group="loop") for x in loops[:a.loops]] + [dict(x, group="clean") for x in clean[:a.clean]]
    with open(a.out, "w") as f:
        for x in picked:
            f.write(json.dumps(x) + "\n")
    print(f"{len(loops)} looping and {len(clean)} clean candidate turns; wrote {len(picked)} to {a.out}")


# ------------------------------------------------------------------ server
def start_server(serve, env_extra, log_path):
    B = os.path.expanduser("~/Work/basalt-test")
    cmd = [serve, "--model-dir", f"{B}/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe", "--dflash-dir",
           f"{B}/ckpt/Qwen4-35B-A3B-Dflash2", "--ctx", str(CTX), "--prefill-chunk", "4096", "--kv", "k8v8",
           "--spec", SPEC, "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ, PICKLE_LOOP_GUARD="0", PATH=f"{B}/venv/bin:/opt/cuda/bin:" + os.environ["PATH"])
    env.update(env_extra)
    p = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(200):
        if p.poll() is not None:
            raise SystemExit(f"server exited, see {log_path}")
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3))["data"]:
                return p
        except Exception:
            pass
        time.sleep(3)
    os.killpg(p.pid, signal.SIGTERM)
    raise SystemExit("server did not load")


def stop_server(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
    except Exception:
        os.killpg(p.pid, signal.SIGKILL)


def post(body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def tool_schema(name):
    return {"type": "function", "function": {"name": name, "description": f"{name} tool",
                                             "parameters": {"type": "object", "properties": {}, "additionalProperties": True}}}


def parse_env(pairs):
    return dict(p.split("=", 1) for p in pairs or [])


def run(a):
    prompts = [json.loads(line) for line in open(a.prompts)]
    seeds = [int(s) for s in a.seeds.split(",")]
    p = start_server(a.serve, parse_env(a.env), a.out + ".server.log")
    results = []
    t0 = time.time()
    try:
        for i, item in enumerate(prompts):
            for seed in seeds:
                body = dict(SAMPLING, model="qwen4-35b-a3b", messages=item["messages"],
                            tools=[tool_schema(n) for n in item["tools"]], max_tokens=a.max_tokens, seed=seed,
                            enable_thinking=True)
                rec = {"id": item["id"], "group": item["group"], "seed": seed}
                try:
                    t = time.time()
                    r = post(body)
                    msg = r["choices"][0]["message"]
                    rec.update(reasoning=msg.get("reasoning_content") or "", content=msg.get("content") or "",
                               tool_calls=len(msg.get("tool_calls") or []), finish=r["choices"][0].get("finish_reason"),
                               completion_tokens=r.get("usage", {}).get("completion_tokens", 0),
                               reasoning_tokens=(r.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
                               seconds=round(time.time() - t, 2))
                except Exception as e:  # noqa: BLE001
                    rec["error"] = str(e)[:300]
                results.append(rec)
                if len(results) == 3 and all("error" in x for x in results):
                    raise SystemExit("first requests all failed: " + results[0]["error"])
            print(f"[{i + 1}/{len(prompts)}] {time.time() - t0:.0f}s", flush=True)
    finally:
        stop_server(p)
    json.dump({"env": parse_env(a.env), "seeds": seeds, "results": results}, open(a.out, "w"), indent=1)


def quality(a):
    import bench as bb  # bench.py: the QA questions and the executed code tasks
    seeds = [int(s) for s in a.seeds.split(",")]
    p = start_server(a.serve, parse_env(a.env), a.out + ".server.log")
    qa = code = 0
    out = {"env": parse_env(a.env), "seeds": seeds}
    try:
        for seed in seeds:
            for q, rx in bb.QA:
                r = post(dict(SAMPLING, model="qwen4-35b-a3b", messages=[{"role": "user", "content": q}],
                              max_tokens=4096, seed=seed, enable_thinking=True))
                qa += bool(re.search(rx, r["choices"][0]["message"].get("content") or ""))
            for prompt, test in bb.CODE:
                r = post(dict(SAMPLING, model="qwen4-35b-a3b", messages=[{"role": "user", "content": prompt}],
                              max_tokens=6144, seed=seed, enable_thinking=True))
                code += bool(bb.run_code(r["choices"][0]["message"].get("content") or "", test))
    finally:
        stop_server(p)
    out.update(qa=qa, qa_total=len(bb.QA) * len(seeds), code=code, code_total=len(bb.CODE) * len(seeds))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


# ------------------------------------------------------------------ compare
def loop_start_and_trip(text):
    """(char where the loop starts, char where the guard trips) or None. The start is the first
    occurrence, inside the guard's last window, of the most repeated unit of that window."""
    trip = thinking_trip(text)
    if trip is None:
        return None
    seen = [(u, e) for u, e in units(text[:trip + 1])]
    window = seen[-THINKING_WINDOW:]
    counts = {}
    for u, _ in window:
        counts[u] = counts.get(u, 0) + 1
    top = max(counts, key=lambda u: (counts[u], is_prose(u)))
    first_end = next(e for u, e in window if u == top)
    start = max(0, first_end - len(top.encode()))
    return start, trip


def summarize(path):
    d = json.load(open(path))
    rows = [r for r in d["results"] if "error" not in r]
    errors = len(d["results"]) - len(rows)
    out = {"errors": errors}
    for g in ("loop", "clean"):
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        looped, wasted, think_chars, comp = 0, [], [], []
        for r in rs:
            text = r["reasoning"]
            think_chars.append(len(text))
            comp.append(r["completion_tokens"])
            ls = loop_start_and_trip(text)
            if ls:
                looped += 1
                wasted.append((ls[1] - ls[0]) / 4.0)  # ~4 chars per token, as loop_guard_corpus.py
        finishes = {}
        for r in rs:
            finishes[r.get("finish")] = finishes.get(r.get("finish"), 0) + 1
        out[g] = {"replays": len(rs), "looped": looped, "loop_rate": round(looped / len(rs), 3),
                  "wasted_tokens_total": round(sum(wasted)), "wasted_tokens_per_replay": round(sum(wasted) / len(rs), 1),
                  "wasted_tokens_per_loop_median": round(statistics.median(wasted), 1) if wasted else 0,
                  "thinking_chars_median": statistics.median(think_chars),
                  "completion_tokens_mean": round(statistics.mean(comp), 1),
                  "completion_tokens_total": sum(comp),
                  "with_tool_call": sum(1 for r in rs if r.get("tool_calls")),
                  "finish": finishes}
    return out


def compare(a):
    for path in a.files:
        print(path)
        print(json.dumps(summarize(path), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("out")
    e.add_argument("--loops", type=int, default=30)
    e.add_argument("--clean", type=int, default=30)
    e.add_argument("--max-chars", type=int, default=150000)
    e.add_argument("--sessions", default="~/.pi/agent/sessions")
    for name in ("run", "quality"):
        r = sub.add_parser(name)
        if name == "run":
            r.add_argument("prompts")
        r.add_argument("out")
        r.add_argument("--serve", required=True)
        r.add_argument("--env", action="append")
        r.add_argument("--seeds", default="1,2")
        r.add_argument("--max-tokens", type=int, default=4096)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"extract": extract, "run": run, "quality": quality, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
