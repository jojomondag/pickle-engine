#!/usr/bin/env python3
"""Synthetic agent turns for draft-acceptance work on tool-call output (no private data).

A long coding-agent history (this repo's own source files read through tool calls, ls/grep/test output),
then N requests whose answer is a short tool call that copies paths, identifiers and code lines from the
context. Sampling like pi sends it (reasoning_effort none, T 0.7, top_p 0.8).

  bench/agent_turns.py --port 8095 [--depth 60000] [--seeds 2] [--temp 0.7] [--out results/agent-<tag>.json]

The server must already run (with PICKLE_ROUND_TRACE=<file> for the round trace). Prints decode tok/s and
draft acceptance per request and in total.
"""
import argparse, json, os, statistics, subprocess, time, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file. Optional 1-based line offset and limit.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                    "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Replace exactly one occurrence of old_string with new_string in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"},
                    "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository root.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                    "required": ["command"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search files for a regex.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"},
                    "glob": {"type": "string"}}, "required": ["pattern"]}}},
]
SYSTEM = ("You are a coding agent working in the repository /work/pickle-engine (a CUDA inference engine). "
          "Use the tools to read, search, edit and run things. Answer with a single tool call when an action is needed. "
          "Be brief.")
FILES = ["src/engine/speculation.h", "src/engine/speculation.cpp", "src/text/prompt_lookup.h", "src/model/step_graph.h",
         "src/model/step_graph.cpp", "src/model/forward.h", "src/model/runtime.h", "src/kernels/dflash/dflash.h",
         "src/engine/session.h", "src/model/weights.h", "src/serve/cli_common.cpp", "src/model/workspace.h",
         "src/kernels/head/head.h", "src/engine/conversation_cache.h", "src/model/forward.cpp", "src/engine/engine.cpp"]
REQUESTS = [
    "Open src/model/forward.cpp at the function dflash_draft_block.",
    "Show me the definition of SpeculationController::decide.",
    "In src/text/prompt_lookup.h change kConfident from 0.96F to 0.95F.",
    "Run the text and speculation unit test.",
    "Search the kernels for kDflashBlockSize.",
    "In src/model/step_graph.cpp rename the local variable `overlap_fold` to `fold_in_background`, first occurrence.",
    "Read src/engine/speculation.h lines 1 to 80.",
    "Where is ModelRuntime::sync_dflash_supplement defined? Find it.",
    "Build the project with cmake in build/ using 16 jobs.",
    "In src/serve/cli_common.cpp, make --dflash-full-head also print a log line; show the edit for the branch that sets dflash_use_draft_head = false.",
    "Open the file that declares class PromptLookup.",
    "Grep for PICKLE_SPEC_STATS in src.",
    "In src/model/forward.cpp replace `const bool use_short = use_draft_head && ctx_.weights->draft_head().codes != nullptr;` with a version that also checks an env switch PICKLE_NO_DRAFT_HEAD.",
    "List the files in src/kernels/dflash.",
    "Read src/model/step_graph.cpp from line 398, 60 lines.",
    "Run git log for the last 5 commits touching src/engine/speculation.cpp.",
    "In src/engine/speculation.h, rename the member function record_plain_round to note_plain_round (declaration only).",
    "Find every call to fork_aux in src/model/forward.cpp.",
    "Open src/kernels/dflash/dflash.h.",
    "Show me how kMaxLookupDrafts is defined.",
    "Run ctest in build with output on failure.",
    "In src/model/runtime.h set the default of dflash_use_draft_head to false.",
    "Read the first 120 lines of src/engine/engine.cpp.",
    "Search for TODO comments in src/model.",
]


def tc(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def history(depth_chars):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "I want to understand how speculative decoding works in this engine and then make some small changes. Start by looking around."}]
    i = 0
    ls = subprocess.run(["bash", "-c", "cd %s && find src -maxdepth 3 -type f | sort | head -400" % ROOT],
                        capture_output=True, text=True).stdout
    msgs += [{"role": "assistant", "content": "", "tool_calls": [tc(i, "bash", {"command": "find src -maxdepth 3 -type f | sort"})]},
             {"role": "tool", "tool_call_id": f"call_{i}", "content": ls}]
    i += 1
    total = len(ls)
    for f in FILES:
        if total >= depth_chars:
            break
        txt = open(os.path.join(ROOT, f)).read()
        numbered = "\n".join(f"{n + 1:5d}\t{l}" for n, l in enumerate(txt.split("\n")))
        numbered = numbered[: max(2000, depth_chars - total)]
        msgs += [{"role": "assistant", "content": "", "tool_calls": [tc(i, "read", {"path": f})]},
                 {"role": "tool", "tool_call_id": f"call_{i}", "content": numbered}]
        i += 1
        total += len(numbered)
        if i % 4 == 0:
            g = subprocess.run(["bash", "-c", "cd %s && grep -rn 'dflash' src/engine | head -40" % ROOT],
                               capture_output=True, text=True).stdout
            msgs += [{"role": "assistant", "content": "", "tool_calls": [tc(i, "grep", {"pattern": "dflash", "path": "src/engine"})]},
                     {"role": "tool", "tool_call_id": f"call_{i}", "content": g},
                     {"role": "user", "content": "Ok, keep going."}]
            i += 1
            total += len(g)
    msgs.append({"role": "assistant", "content": "I have read the speculation path: the controller picks DFlash2 block drafts or prompt-lookup drafts per round and the step runner verifies them in one graph. What next?"})
    return msgs


def run(port, msgs, temp, seed, max_tokens, top_p):
    body = {"model": "qwen4-35b-a3b", "messages": msgs, "tools": TOOLS, "max_tokens": max_tokens,
            "temperature": temp, "top_p": top_p, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = {}; dn = da = 0; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            if isinstance(d.get("timings"), dict):
                dn += d["timings"].get("draft_n", 0); da += d["timings"].get("draft_n_accepted", 0)
            ch = d.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                for t in delta.get("tool_calls") or []:
                    piece += (t.get("function") or {}).get("name") or ""
                    piece += (t.get("function") or {}).get("arguments") or ""
                if piece and first is None:
                    first = time.time()
                text += piece
    t1 = time.time()
    ct = usage.get("completion_tokens", 0)
    return {"decode": (ct - 1) / (t1 - first) if first and ct > 1 else 0, "ttft": (first or t1) - t0,
            "tokens": ct, "prompt": usage.get("prompt_tokens", 0), "draft_n": dn, "draft_acc": da, "text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--depth", type=int, default=60000, help="history size in tokens (approx., 3.3 chars/token)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--requests", type=int, default=len(REQUESTS))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    hist = history(int(a.depth * 3.3))
    run(a.port, hist + [{"role": "user", "content": "Say ok."}], a.temp, 1, 8, a.top_p)  # warm the prefix cache
    recs = []
    for seed in range(1, a.seeds + 1):
        for q in REQUESTS[: a.requests]:
            r = run(a.port, hist + [{"role": "user", "content": q}], a.temp, seed, a.max_tokens, a.top_p)
            r.update(seed=seed, q=q)
            recs.append(r)
            print(f"{r['decode']:7.1f} tok/s  {r['tokens']:4d} tok  acc {r['draft_acc']}/{r['draft_n']}  "
                  f"prompt {r['prompt']}  ttft {r['ttft']:.2f}s  {r['text'][:90]!r}", flush=True)
    toks = sum(r["tokens"] - 1 for r in recs if r["tokens"] > 1)
    secs = sum((r["tokens"] - 1) / r["decode"] for r in recs if r["decode"] > 0)
    dn = sum(r["draft_n"] for r in recs); da = sum(r["draft_acc"] for r in recs)
    summ = {"requests": len(recs), "tok_s_tokens_weighted": toks / secs if secs else 0,
            "median_tok_s": statistics.median(r["decode"] for r in recs), "accept": da / dn if dn else 0,
            "mean_tokens": statistics.mean(r["tokens"] for r in recs), "prompt": recs[0]["prompt"]}
    print(json.dumps(summ))
    if a.out:
        json.dump({"summary": summ, "records": recs}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
