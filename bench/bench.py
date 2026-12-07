#!/usr/bin/env python3
"""Compare Basalt packs on answer quality (exact-answer questions + executed code tasks) and speed
(decode per workload, prefill). usage: bench_all.py '{"label": "pack-stem", ...}'"""
import hashlib, shutil, json, os, random, re, signal, statistics, subprocess, sys, tempfile, time, urllib.request, math
from concurrent.futures import ThreadPoolExecutor

B = os.path.expanduser("~/Work/basalt-test")
PORT = 8095
CHUNK = os.environ.get("PICKLE_CHUNK", "4096")
PACKS = {"pickle": "Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"}
# Importable (bench/ab-real.py reuses the prompts, the request and the server command): the argv
# parsing and the run itself only happen when this file is the script.
SERVE = sys.argv[1] if __name__ == "__main__" else None
TAG = (sys.argv[2] if len(sys.argv) > 2 else "run") if __name__ == "__main__" else "import"
PROFILE = "serve"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", f"bench-{TAG}.json")

QA = [  # (question, regex the answer must contain)
    ("What is 17 * 23? Answer with just the number.", r"\b391\b"),
    ("What is 2 to the power of 10? Answer with just the number.", r"\b1024\b"),
    ("What is 15% of 240? Answer with just the number.", r"\b36\b"),
    ("What is 1234 + 8766? Answer with just the number.", r"\b10,?000\b"),
    ("What is the capital of Australia? One word.", r"Canberra"),
    ("What is the chemical symbol for gold?", r"\bAu\b"),
    ("Who wrote the novel 1984? Give the author's surname.", r"Orwell"),
    ("What is the largest planet in the solar system?", r"Jupiter"),
    ("In which year did World War II end?", r"\b1945\b"),
    ("At what temperature in Fahrenheit does water boil at sea level?", r"\b212\b"),
    ("Vad heter Sveriges huvudstad? Svara med ett ord.", r"Stockholm"),
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Answer with just the number.", r"\b5\b"),
    ("What number comes next: 2, 6, 12, 20, 30, ? Answer with just the number.", r"\b42\b"),
    ("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no.", r"\byes\b"),
    ("How many legs does a spider have? Answer with just the number.", r"\b8\b"),
    ("What is the square root of 169? Answer with just the number.", r"\b13\b"),
    ("Which gas do plants absorb from the air for photosynthesis?", r"carbon dioxide|CO2|CO₂"),
    ("How many days are in a leap year? Answer with just the number.", r"\b366\b"),
    ("Translate to English: 'Jag tycker om att läsa böcker.'", r"(?i)I (like|enjoy|love) (to read|reading) books"),
    ("What is the derivative of x^3 with respect to x?", r"3\s*\*?\s*x\s*(\^|\*\*)\s*2|3x²|3x\^2"),
]
CODE = [  # (task, test code run against the extracted function)
    ("Write a Python function is_prime(n) that returns True if n is prime. Only the code.",
     "assert is_prime(2) and is_prime(97) and not is_prime(1) and not is_prime(91) and not is_prime(0)"),
    ("Write a Python function reverse_words(s) that reverses the order of words in a sentence. Only the code.",
     "assert reverse_words('hello big world') == 'world big hello'"),
    ("Write a Python function fib(n) returning the n-th Fibonacci number with fib(0)=0, fib(1)=1. Only the code.",
     "assert [fib(i) for i in range(10)] == [0,1,1,2,3,5,8,13,21,34]"),
    ("Write a Python function count_vowels(s) that counts a, e, i, o, u (case-insensitive). Only the code.",
     "assert count_vowels('Hello World') == 3 and count_vowels('AEIOU') == 5"),
    ("Write a Python function flatten(lst) that flattens an arbitrarily nested list. Only the code.",
     "assert flatten([1,[2,[3,[4]]],5]) == [1,2,3,4,5]"),
]
SPEED = {
    "svg": ("Generate an SVG of a pelican riding a bicycle. Output only the SVG code.", 1500),
    "codegen": ("Write a complete Python command-line todo app with add, list, done and delete commands, stored in a JSON file.", 1200),
    "chat": ("Explain to a friend, casually, why the sky is blue and sunsets are red.", 500),
    "prose": ("Write a 700-word short story about a lighthouse keeper who finds a message in a bottle.", 1000),
}
LONG_PREFIX = None  # set below FILLER: ~4,000 tokens of context before the codegen prompt (long-prompt decode)
FILLER = ("The history of the lighthouse goes back to ancient times, when fires were lit on hilltops to guide ships. "
          "Later, towers were built with lamps and lenses that could be seen from far away. ") * 400
LONG_PREFIX = FILLER[: len(FILLER) // 4] + "\n\nThat was background reading only. Now a separate task: "
SPEED["longcode"] = (LONG_PREFIX + SPEED["codegen"][0], 1200)

# Real-settings decode: the way Fast Friend actually runs (sampling + thinking), NOT greedy. 4 seeds each,
# median decode tok/s; `real` = geomean. This is the keep criterion for every lever after it.
REAL_TEMP = float(os.environ.get("PICKLE_REAL_TEMP", "0.7"))
REAL_TOP_P = float(os.environ.get("PICKLE_REAL_TOP_P", "0.95"))
REAL_SEEDS = [1, 2, 3, 4]
REAL_ONLY = os.environ.get("PICKLE_REAL_ONLY", "0") == "1"  # fast A/B: the real workloads only
AGENT_ONLY = os.environ.get("PICKLE_REAL_AGENT", "0") == "1"  # only the real_agent workload (see below)
AGENT2_ONLY = os.environ.get("PICKLE_REAL_AGENT2", "0") == "1"  # only the real_agent2 workload (bench/agent2.py)
REAL = {
    "real_chat": ("Explain, step by step and thinking it through carefully, why the sky is blue and why "
                  "sunsets are red, then say what would change if there were no atmosphere at all.", 1500),
    "real_code": ("Write a complete Python command-line todo app with add, list, done and delete commands, "
                  "stored in a JSON file. Think about the design first, then write the code.", 1500),
    "real_mixed": ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Work it "
                   "out carefully, then write a short Python function that generalises the same puzzle for "
                   "any total and any difference.", 1500),
}


def post(body, stream=False, timeout=600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)


def ask(q, mt=300):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": q}], "max_tokens": mt, "temperature": 0,
            "enable_thinking": False}
    return json.load(post(body))["choices"][0]["message"]["content"] or ""


def run_code(answer, test):
    m = re.search(r"```(?:python)?\n(.*?)```", answer, re.S)
    src = (m.group(1) if m else answer) + "\n" + test + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(src)
        try:
            return subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=10).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def stream_speed(prompt, mt):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "enable_thinking": False}
    t0 = time.time(); first = None; usage = {}
    for line in post(body):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("timings"):
            usage = {"completion_tokens": d["timings"].get("predicted_n", 0), "prompt_tokens": d["timings"].get("prompt_n", 0)}
        if d.get("usage"):
            usage = d["usage"]
        ch = d.get("choices") or []
        if ch and ch[0]["delta"].get("content") and first is None:
            first = time.time()
    t1 = time.time()
    ct = usage.get("completion_tokens", 0)
    return {"decode": (ct - 1) / (t1 - first) if first and ct > 1 else 0, "ttft": (first or t1) - t0,
            "prompt_tokens": usage.get("prompt_tokens", 0), "tokens": ct}


def real_stream_speed(prompt, mt, seed, timeout=600):
    # Sampling + thinking: the first token may be a reasoning_content delta, so count the first delta of
    # EITHER channel as the start; completion_tokens already includes the reasoning tokens.
    # `path` hashes the generated text (both channels): two requests with the same path sampled the
    # same tokens. `timeout` is a hard wall-clock cap on the whole request.
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt,
            "temperature": REAL_TEMP, "top_p": REAL_TOP_P, "seed": seed,
            "stream": True, "stream_options": {"include_usage": True}, "enable_thinking": True}
    t0 = time.time(); first = None; usage = {}; draft = {"n": 0, "acc": 0}; h = hashlib.sha1()
    th = {"r": hashlib.sha1(), "c": hashlib.sha1()}   # the text itself, independent of how it was chunked
    for line in post(body, timeout=min(timeout, 120)):
        if time.time() - t0 > timeout:
            raise TimeoutError(f"request exceeded {timeout}s")
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        if isinstance(d.get("timings"), dict):
            tm = d["timings"]
            draft["n"] += tm.get("draft_n", 0)
            draft["acc"] += tm.get("draft_n_accepted", 0)
        ch = d.get("choices") or []
        if ch:
            delta = ch[0].get("delta") or {}
            if (delta.get("content") or delta.get("reasoning_content")) and first is None:
                first = time.time()
            h.update(("r" + (delta.get("reasoning_content") or "") + "c" + (delta.get("content") or "")).encode())
            th["r"].update((delta.get("reasoning_content") or "").encode())
            th["c"].update((delta.get("content") or "").encode())
    t1 = time.time()
    ct = usage.get("completion_tokens", 0)
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {"decode": (ct - 1) / (t1 - first) if first and ct > 1 else 0, "ttft": (first or t1) - t0,
            "tokens": ct, "reasoning": rt, "draft_n": draft["n"], "draft_acc": draft["acc"],
            "path": h.hexdigest()[:16], "text": (th["r"].hexdigest()[:8] + th["c"].hexdigest()[:8])}


# ------------------------------------------------------------------------------------------- real_agent
# Synthetic agent workload shaped like the user's real Fast Friend turns (PROGRESS.md, "where real turns
# spend wall time"): a long STABLE prefix (system prompt + tool schemas + an accumulated history of tool
# calls and tool results, ~100-150K tokens, 98 % of it served from the prefix cache), then short turns that
# each add one small uncached tool result (~100-200 tokens) and ask for the next tool call (~120 tokens of
# JSON). Sampling as pi sends it (T 0.7, top_p 0.8). Two variants: `real_agent` sends NO thinking field, exactly
# like the user's client (the server then defaults to effort high with an open <think>, so the model decides per
# turn whether to think: what the user feels today); `real_agent_nothink` turns thinking off explicitly
# (enable_thinking false + reasoning_effort none: what they would feel with thinking off). All content is synthetic
# (seeded PRNG), nothing private. Per turn: TTFT, the small prefill (prompt_n / prompt_ms), decode tok/s,
# draft acceptance and the turn's wall time; headline = median turn wall time and decode tok/s at depth.
AGENT_TEMP, AGENT_TOP_P = 0.7, 0.8
AGENT_CTX = int(os.environ.get("PICKLE_AGENT_CTX", "262144"))
AGENT_DEPTHS = [int(x) for x in os.environ.get("PICKLE_AGENT_DEPTHS", "100000,150000").split(",") if x]
AGENT_TURNS = int(os.environ.get("PICKLE_AGENT_TURNS", "16"))
AGENT_MAX_TOKENS = int(os.environ.get("PICKLE_AGENT_MAX_TOKENS", "1500"))   # p90 real output is ~1.6K
AGENT_VARIANTS = [v for v in os.environ.get("PICKLE_AGENT_VARIANTS", "think,nothink").split(",") if v]
AGENT_CHARS_PER_TOKEN = 3.1   # measured on this history (prompt_tokens vs chars), used only to size it
_W = ("alpha beta gamma delta cache index token buffer stream parser config router engine kernel block layer "
      "shard queue worker session snapshot prefix decode verify draft accept graph launch tensor weight scale "
      "server client request response handler module loader writer reader socket thread lock event table").split()
AGENT_TOOLS = [
    {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object",
     "properties": props, "required": list(props)[:1]}}}
    for n, d, props in [
        ("read", "Read a file from the workspace. Returns the content with line numbers.",
         {"path": {"type": "string", "description": "Path relative to the workspace root"},
          "offset": {"type": "integer"}, "limit": {"type": "integer"}}),
        ("bash", "Run a shell command in the workspace and return stdout and stderr.",
         {"command": {"type": "string"}, "timeout": {"type": "integer", "description": "seconds"}}),
        ("edit", "Replace an exact string in a file with a new string.",
         {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}),
        ("write", "Write a whole file.", {"path": {"type": "string"}, "content": {"type": "string"}}),
        ("grep", "Search files with a regular expression.",
         {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}),
        ("ls", "List a directory.", {"path": {"type": "string"}}),
    ]]
AGENT_SYSTEM = ("You are a coding agent working in a software repository. You act only through the tools you are "
                "given. Every reply is exactly one tool call unless the task is finished. Keep explanations out of "
                "your replies; the user reads the tool results. Prefer small, verifiable steps: read before you "
                "edit, run the tests after you edit, and never guess file contents.\n\n"
                + "\n".join(f"- Rule {i}: when working on the {a} {b}, check the {c} first and keep the {d} intact."
                            for i, (a, b, c, d) in enumerate(zip(_W * 3, _W[7:] * 3 + _W[:7], _W[3:] * 3 + _W[:3],
                                                                   _W[11:] * 3 + _W[:11])))
                )


def _agent_code(rng, lines):
    out = []
    for i in range(lines):
        a, b, c = rng.choice(_W), rng.choice(_W), rng.choice(_W)
        k = rng.random()
        if k < 0.15:
            out.append(f"def {a}_{b}({c}, {rng.choice(_W)}_count={rng.randint(1, 64)}):")
        elif k < 0.3:
            out.append(f'    """Return the {a} {b} for the given {c}."""')
        elif k < 0.6:
            out.append(f"    {a}_{c} = {b}.get_{c}({rng.randint(0, 4096)}) + {rng.choice(_W)}_{rng.randint(1, 9)}")
        elif k < 0.75:
            out.append(f"    if {a}_{b} > {rng.randint(1, 512)}:\n        raise ValueError('bad {c}: %d' % {a}_{b})")
        else:
            out.append(f"    return {{'{a}': {b}_{c}, '{c}': {rng.random():.4f}}}")
    return "\n".join(f"{i + 1:5d}\t{l}" for i, l in enumerate(out))


def _agent_tool_result(rng, name, size_chars):
    if name == "read":
        body = _agent_code(rng, max(4, size_chars // 52))
    elif name == "bash":
        rows = []
        while sum(len(r) + 1 for r in rows) < size_chars:
            k = rng.random()
            if k < 0.4:
                rows.append(f"tests/test_{rng.choice(_W)}.py::test_{rng.choice(_W)}_{rng.choice(_W)} "
                            f"{'PASSED' if rng.random() < 0.9 else 'FAILED'} [{rng.randint(1, 99):3d}%]")
            elif k < 0.7:
                rows.append(f"[{rng.randint(1, 200)}/{rng.randint(200, 400)}] Building CUDA object src/{rng.choice(_W)}/"
                            f"{rng.choice(_W)}_{rng.choice(_W)}.cu.o")
            else:
                rows.append(f"{rng.choice(['-rw-r--r--', 'drwxr-xr-x'])} 1 dev dev {rng.randint(100, 99999):6d} "
                            f"Dec  {rng.randint(1, 9)} {rng.randint(10, 23)}:{rng.randint(10, 59)} {rng.choice(_W)}_{rng.choice(_W)}.py")
        body = "\n".join(rows)
    elif name == "grep":
        body = "\n".join(f"src/{rng.choice(_W)}/{rng.choice(_W)}.py:{rng.randint(1, 900)}:    "
                         f"{rng.choice(_W)}_{rng.choice(_W)} = {rng.choice(_W)}({rng.randint(0, 99)})"
                         for _ in range(max(2, size_chars // 60)))
    else:
        body = f"OK: {rng.randint(1, 40)} lines changed in src/{rng.choice(_W)}/{rng.choice(_W)}.py"
    return body[:max(size_chars, 40)]


def _agent_call(rng, i):
    name = rng.choice(["read", "read", "bash", "grep", "edit", "ls"])
    path = f"src/{rng.choice(_W)}/{rng.choice(_W)}_{rng.choice(_W)}.py"
    args = {"read": {"path": path}, "bash": {"command": f"pytest -q tests/test_{rng.choice(_W)}.py"},
            "grep": {"pattern": f"{rng.choice(_W)}_{rng.choice(_W)}", "path": "src"}, "ls": {"path": path.rsplit('/', 1)[0]},
            "edit": {"path": path, "old_string": f"{rng.choice(_W)}_count=8", "new_string": f"{rng.choice(_W)}_count=16"}}[name]
    return name, {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args)}}]}


def agent_history(depth_tokens, seed=7):
    """messages = system + one task + a chain of (assistant tool call, tool result) of ~depth_tokens."""
    rng = random.Random(seed * 1000003 + depth_tokens)
    msgs = [{"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": "The decode path regressed after the last refactor. Find the cause in this "
                                        "repository, fix it, and keep the test suite green."}]
    target = depth_tokens * AGENT_CHARS_PER_TOKEN
    chars, i = sum(len(m["content"]) for m in msgs), 0
    while chars < target:
        name, call = _agent_call(rng, i)
        size = rng.choice([600, 1500, 3000, 6000, 12000])     # mix of short outputs and whole-file reads
        res = {"role": "tool", "tool_call_id": f"call_{i}", "content": _agent_tool_result(rng, name, size)}
        msgs += [call, res]
        chars += len(res["content"]) + len(call["tool_calls"][0]["function"]["arguments"]) + 40
        i += 1
    return msgs, i


def agent_turn(messages, seed, max_tokens=None, timeout=300, nothink=False, tools=None, top_k=None):
    """One streamed agent turn. Returns the timing record and the assistant message to append."""
    body = {"model": "qwen4-35b-a3b", "messages": messages, "tools": tools or AGENT_TOOLS, "max_tokens": max_tokens or AGENT_MAX_TOKENS,
            "temperature": AGENT_TEMP, "top_p": AGENT_TOP_P, "seed": seed,
            "stream": True, "stream_options": {"include_usage": True}}
    if top_k:
        body["top_k"] = top_k
    if nothink:
        body.update(enable_thinking=False, reasoning_effort="none")
    t0 = time.time(); first = None; usage = {}; tm = {}; h = hashlib.sha1()
    content, reasoning, calls = "", "", {}
    data = json.dumps(body).encode()       # client-side serialization, timed apart (pi does it in JS)
    t_json = time.time()
    resp = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data,
                                  {"Content-Type": "application/json"}), timeout=min(timeout, 600))
    ts = {"c_t0": t0, "c_json": t_json, "c_resp": time.time()}   # client stage times (epoch s), tools/turn_spans.py
    for line in resp:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"turn exceeded {timeout}s")
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        ts.setdefault("c_line1", time.time())
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
            ts["c_usage"] = time.time()
        if isinstance(d.get("timings"), dict):
            tm = d["timings"]
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            got = False
            if delta.get("content"):
                content += delta["content"]; got = True
            if delta.get("reasoning_content"):
                reasoning += delta["reasoning_content"]; got = True
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"id": tc.get("id") or "", "name": "", "arguments": ""})
                f = tc.get("function") or {}
                c["id"] = tc.get("id") or c["id"]
                c["name"] += f.get("name") or ""
                c["arguments"] += f.get("arguments") or ""
                got = True
            if got:
                ts["c_lastdelta"] = time.time()
            if got and first is None:
                first = time.time()
            h.update(json.dumps(delta, sort_keys=True).encode())
    t1 = time.time()
    ct = usage.get("completion_tokens", 0)
    rec = {"wall": t1 - t0, "ttft": (first or t1) - t0, "tokens": ct, "client_json_ms": (t_json - t0) * 1000,
           "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
           "prompt_tokens": usage.get("prompt_tokens", 0), "prompt_n": tm.get("prompt_n", 0), "cache_n": tm.get("cache_n", 0),
           "prompt_ms": tm.get("prompt_ms", 0.0), "predicted_ms": tm.get("predicted_ms", 0.0),
           "draft_n": tm.get("draft_n", 0), "draft_acc": tm.get("draft_n_accepted", 0),
           "tool_call": bool(calls), "path": h.hexdigest()[:16], "ts": dict(ts, c_t1=t1), "body_bytes": len(data)}
    # A tool call is streamed as one burst at the end (the parser holds it back), so client-side TTFT ~ wall and
    # client decode timing is meaningless: decode speed comes from the server's predicted_ms, and the per-turn
    # fixed cost is the wall time spent neither prefilling nor decoding (HTTP, template, tokenize, cache lookup).
    rec["decode"] = (ct - 1) / (rec["predicted_ms"] / 1000) if rec["predicted_ms"] > 0 and ct > 1 else 0
    rec["fixed_ms"] = max(0.0, rec["wall"] * 1000 - rec["prompt_ms"] - rec["predicted_ms"])
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = [{"id": c["id"] or f"call_x{k}", "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"]}} for k, c in sorted(calls.items())]
    return rec, msg


def agent_session(depth, turns=None, seed=1, history_seed=7, timeout=300, nothink=False):
    """Turn 0 prefills the whole prefix (reported apart); turns 1..N each add one ~100-200-token tool result."""
    msgs, _ = agent_history(depth, history_seed)
    rng = random.Random(seed)
    first, msg = agent_turn(msgs, seed, timeout=timeout, nothink=nothink)
    out = []
    for t in range(turns or AGENT_TURNS):
        msgs = msgs + [msg]
        if msg.get("tool_calls"):
            tc = msg["tool_calls"][0]
            name = tc["function"]["name"] if tc["function"]["name"] in {"read", "bash", "grep", "edit", "ls", "write"} else "bash"
            msgs.append({"role": "tool", "tool_call_id": tc["id"],
                         "content": _agent_tool_result(rng, name, rng.choice([300, 450, 600]))})
        else:
            msgs.append({"role": "user", "content": "Continue with the next step. " +
                         _agent_tool_result(rng, "bash", rng.choice([300, 450, 600]))})
        rec, msg = agent_turn(msgs, seed * 1000 + t + 1, timeout=timeout, nothink=nothink)
        rec["turn"] = t + 1
        out.append(rec)
    return first, out


# ------------------------------------------------------------------------------------------- real_agent2
# Representative agent workload (bench/agent2.py): frozen closed-loop histories written by the model itself in a
# simulated repository, replayed open loop at depth like the real-turn replay (bench/real_round_trace.py). Per
# session: turn 0 (the full prefill, reported apart) then N scored turns, each the history up to the model's next
# reply. Sampling exactly as pi sends it (T 0.7, top_p 0.8, top_k 20); variants think (no thinking field) / nothink.
def _agent2():
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def agent2_session(k, turns=None, seed=1, timeout=300, nothink=False):
    """Session k of real_agent2 (history s<k%3+1> at depth DEPTHS[k%3]); seed sets the sampling seeds."""
    A = _agent2()
    ids = A.frozen_sessions()
    n, depth = ids[k % len(ids)], A.DEPTHS[k % len(A.DEPTHS)]
    reqs, tools = A.frozen_requests(n, depth, (turns or A.TURNS) + 1)
    first, _ = agent_turn(reqs[0], seed * 1000, max_tokens=1024, timeout=timeout, nothink=nothink, tools=tools, top_k=20)
    out = []
    for t, m in enumerate(reqs[1:]):
        rec, _ = agent_turn(m, seed * 1000 + t + 1, max_tokens=1024, timeout=timeout, nothink=nothink, tools=tools, top_k=20)
        rec["turn"] = t + 1
        out.append(rec)
    return first, out


def agent_summary(first, recs):
    med = lambda k: round(statistics.median(r[k] for r in recs), 4) if recs else 0
    dn = sum(r["draft_n"] for r in recs); da = sum(r["draft_acc"] for r in recs)
    tok = sum(max(0, r["tokens"] - 1) for r in recs); dec_s = sum(r["predicted_ms"] for r in recs) / 1000
    return {"depth_tokens": first["prompt_tokens"], "first_prefill_s": round(first["ttft"], 2),
            "first_prefill_tok_s": round(first["prompt_n"] / (first["prompt_ms"] / 1000), 0) if first["prompt_ms"] else 0,
            "turns": len(recs), "wall_med_s": med("wall"), "ttft_med_s": med("ttft"), "prompt_n_med": med("prompt_n"),
            "prompt_ms_med": med("prompt_ms"), "decode_ms_med": med("predicted_ms"), "fixed_ms_med": med("fixed_ms"),
            "tokens_med": med("tokens"),
            "decode_med": med("decode"), "decode_tokw": round(tok / dec_s, 1) if dec_s else 0,
            "accept": round(da / dn, 3) if dn else 0.0, "tool_call_frac": round(sum(r["tool_call"] for r in recs) / max(1, len(recs)), 2),
            "think_frac": round(sum(1 for r in recs if r["reasoning"] > 0) / max(1, len(recs)), 2),
            "cache_miss_turns": sum(1 for r in recs if r["prompt_n"] > 4096)}


def wait_loaded(p):
    for _ in range(200):
        if p.poll() is not None:
            return False
        try:
            d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3))
            if d["data"]:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def server_cmd(serve, stem, port, agent=False):
    """The exact server command line of the bench (ab-real.py starts its servers with it too). agent=True: the
    live Fast Friend server's context and snapshot flags (basalt-serve), for the real_agent workload."""
    ctx = str(AGENT_CTX) if agent else "32768"
    extra = ["--snapshots", "16"] if agent else []
    return [serve, "--model-dir", f"{B}/ckpt/{stem}", "--dflash-dir", f"{B}/ckpt/Qwen4-35B-A3B-Dflash2", "--ctx", ctx,
            "--prefill-chunk", CHUNK, "--kv", "k8v8", "--spec", "auto", *extra, "--host", "127.0.0.1", "--port", str(port)]


def server_env(extra=None):
    # The loop guard stays off: a bench measures what the model writes, to its last token.
    # PICKLE_DET_WARMUP=1: the server's startup warmup uses a fixed seed, so every fresh bench server
    # samples the same token path (sup-fast-path: a random warmup seed made ~1 in 4 servers "flip" to a
    # different path for every request, 1-5 % per run). Overridable: PICKLE_DET_WARMUP=0 in the caller's
    # environment or in `extra`. The live server's default is unchanged (off).
    env = dict(os.environ, PICKLE_LOOP_GUARD="0", PATH=f"{B}/venv/bin:/opt/cuda/bin:" + os.environ["PATH"])
    env.setdefault("PICKLE_DET_WARMUP", "1")
    env.update(extra or {})
    return env


def warmup_seed_fixed(env):
    """True when a server started with `env` gives its startup warmup a fixed seed."""
    try:
        return int(env.get("PICKLE_DET_WARMUP", "0") or 0) != 0
    except ValueError:
        return False


def bench(label, stem):
    env = server_env()
    log = open(OUT + ".server.log", "w")
    p = subprocess.Popen(server_cmd(SERVE, stem, PORT, agent=AGENT_ONLY or AGENT2_ONLY), stdout=log, stderr=log, env=env,
                         start_new_session=True)
    res = {"pack": stem, "warmup_seed_fixed": warmup_seed_fixed(env)}
    try:
        if not wait_loaded(p):
            res["error"] = "did not load"
            return res
        if shutil.which("lact"):   # memory overclock profile, only on the main desktop
            subprocess.run(["lact", "cli", "profile", "set", PROFILE], capture_output=True)
        time.sleep(2)
        if AGENT2_ONLY:
            # PICKLE_REAL_AGENT2=1: only the real_agent2 workload, 3 sessions (75K / 120K / 165K) per variant.
            for variant in AGENT_VARIANTS:
                nothink = variant == "nothink"
                pre = "real_agent2" + ("_nothink" if nothink else "")
                allrecs = []
                for k in range(3):
                    first, recs = agent2_session(k, seed=1, nothink=nothink)
                    sm = agent_summary(first, recs)
                    res[f"{pre}_s{k}"] = sm
                    res[f"{pre}_s{k}_turns"] = [first] + recs
                    allrecs += recs
                    print(f"{pre}_s{k}: depth {sm['depth_tokens']} first prefill {sm['first_prefill_s']}s | turn wall med "
                          f"{sm['wall_med_s']}s (prefill {sm['prompt_n_med']} tok in {sm['prompt_ms_med']} ms, decode "
                          f"{sm['decode_ms_med']} ms, fixed {sm['fixed_ms_med']} ms) | decode tokw {sm['decode_tokw']} tok/s, "
                          f"accept {sm['accept']}, tokens med {sm['tokens_med']}, think {sm['think_frac']}", flush=True)
                tot = agent_summary(first, allrecs)
                res[pre] = tot["decode_tokw"]
                res[pre + "_wall_med"] = tot["wall_med_s"]
                res[pre + "_summary"] = tot
            return res
        if AGENT_ONLY:
            # PICKLE_REAL_AGENT=1: only the real_agent workload, one session per depth (headline per depth).
            for variant, depth in [(v, d) for v in AGENT_VARIANTS for d in AGENT_DEPTHS]:
                nothink = variant == "nothink"
                first, recs = agent_session(depth, nothink=nothink)
                sm = agent_summary(first, recs)
                key = f"real_agent{'_nothink' if nothink else ''}_{depth // 1000}k"
                res[key] = sm
                res[key + "_turns"] = [first] + recs
                print(f"{key}: depth {sm['depth_tokens']} first prefill {sm['first_prefill_s']}s | turn wall med "
                      f"{sm['wall_med_s']}s ttft {sm['ttft_med_s']}s (prefill {sm['prompt_n_med']} tok in "
                      f"{sm['prompt_ms_med']} ms, decode {sm['decode_ms_med']} ms, fixed {sm['fixed_ms_med']} ms) | decode med {sm['decode_med']:.0f} "
                      f"tokw {sm['decode_tokw']} tok/s, accept {sm['accept']}, tokens med {sm['tokens_med']}, "
                      f"tool calls {sm['tool_call_frac']}, think {sm['think_frac']}, misses {sm['cache_miss_turns']}",
                      flush=True)
            for v in AGENT_VARIANTS:
                pre = "real_agent" + ("_nothink" if v == "nothink" else "")
                res[pre + "_wall_med"] = round(statistics.median(res[f"{pre}_{d // 1000}k"]["wall_med_s"]
                                                                 for d in AGENT_DEPTHS), 4)
            return res
        if REAL_ONLY:
            # Fast A/B (the real keep criterion): skip QA, code, greedy and prefill.
            real_vals = {}
            for k, (prompt, mt) in REAL.items():
                runs = [real_stream_speed(prompt, mt, seed) for seed in REAL_SEEDS]
                real_vals[k] = statistics.median(r["decode"] for r in runs)
                res[k] = round(real_vals[k], 1)
                res[k + "_reasoning"] = sum(r["reasoning"] for r in runs) // len(runs)
                dn = sum(r["draft_n"] for r in runs)
                da = sum(r["draft_acc"] for r in runs)
                res[k + "_accept"] = round(da / dn, 3) if dn else 0.0
            pos = [real_vals[k] for k in REAL if real_vals[k] > 0]
            res["real"] = round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 1) if pos else 0
            res["mem_clock"] = subprocess.run(["nvidia-smi", "--query-gpu=clocks.mem", "--format=csv,noheader"],
                                              capture_output=True, text=True).stdout.strip()
            res["profile_after"] = (subprocess.run(["lact", "cli", "profile", "get"], capture_output=True, text=True).stdout.strip()
                                    if shutil.which("lact") else "none")
            pf = stream_speed("Summarize this text in one sentence:\n\n" + FILLER, 30)
            res["prefill"] = round(pf["prompt_tokens"] / pf["ttft"]) if pf["ttft"] else 0
            res["prefill_tokens"] = pf["prompt_tokens"]
        else:
          with ThreadPoolExecutor(1) as ex:
            qa = list(ex.map(lambda x: bool(re.search(x[1], ask(x[0]), re.I)), QA))
            code = list(ex.map(lambda x: run_code(ask(x[0], 800), x[1]), CODE))
          res["qa"] = sum(qa); res["code"] = sum(code)
          for k, (prompt, mt) in SPEED.items():
              runs = [stream_speed(prompt, mt) for _ in range(3)]
              res[k] = round(statistics.median(r["decode"] for r in runs))
          # Real-settings decode (sampling + thinking): the keep criterion. 4 seeds, median per workload.
          real_vals = {}
          for k, (prompt, mt) in REAL.items():
              runs = [real_stream_speed(prompt, mt, seed) for seed in REAL_SEEDS]
              real_vals[k] = statistics.median(r["decode"] for r in runs)
              res[k] = round(real_vals[k], 1)
              res[k + "_reasoning"] = sum(r["reasoning"] for r in runs) // len(runs)
              dn = sum(r["draft_n"] for r in runs)
              da = sum(r["draft_acc"] for r in runs)
              res[k + "_accept"] = round(da / dn, 3) if dn else 0.0
          pos = [real_vals[k] for k in REAL if real_vals[k] > 0]
          res["real"] = round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 1) if pos else 0
          res["mem_clock"] = subprocess.run(["nvidia-smi", "--query-gpu=clocks.mem", "--format=csv,noheader"],
                                            capture_output=True, text=True).stdout.strip()
          res["profile_after"] = (subprocess.run(["lact", "cli", "profile", "get"], capture_output=True, text=True).stdout.strip()
                                  if shutil.which("lact") else "none")
          pf = stream_speed("Summarize this text in one sentence:\n\n" + FILLER, 30)
          res["prefill"] = round(pf["prompt_tokens"] / pf["ttft"]) if pf["ttft"] else 0
          res["prefill_tokens"] = pf["prompt_tokens"]
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
        time.sleep(5)
    return res


if __name__ == "__main__":
  results = {}
  for label, stem in PACKS.items():
      r = bench(label, stem)
      results[label] = r
      json.dump(results, open(OUT, "w"), indent=1)
      if "error" in r:
          print(f"{label:16s} ERROR {r['error']}", flush=True)
      elif AGENT2_ONLY:
          print(f"{label:16s} real_agent2 decode {r.get('real_agent2')} tok/s turn wall med {r.get('real_agent2_wall_med')} s, "
                f"nothink {r.get('real_agent2_nothink')} tok/s {r.get('real_agent2_nothink_wall_med')} s", flush=True)
      elif AGENT_ONLY:
          print(f"{label:16s} real_agent turn wall median {r.get('real_agent_wall_med')} s, "
                f"real_agent_nothink {r.get('real_agent_nothink_wall_med')} s", flush=True)
      elif REAL_ONLY:
          print(f"{label:16s} QA - code -  (real only)  prefill {r['prefill']} tok/s"
                f"  | REAL chat {r.get('real_chat')} code {r.get('real_code')} mixed {r.get('real_mixed')}"
                f"  real {r.get('real')} tok/s  mem {r['mem_clock']} profile {r['profile_after']}", flush=True)
      else:
          print(f"{label:16s} QA {r['qa']}/{len(QA)}  code {r['code']}/{len(CODE)}  svg {r['svg']}  code-gen {r["codegen"]}"
                f"  longcode {r.get("longcode")}  chat {r["chat"]}  prose {r['prose']}  prefill {r['prefill']} tok/s"
                f"  | REAL chat {r.get('real_chat')} code {r.get('real_code')} mixed {r.get('real_mixed')}"
                f"  real {r.get('real')} tok/s  mem {r['mem_clock']} profile {r['profile_after']}", flush=True)
  print("BENCH_DONE", flush=True)
