#!/usr/bin/env python3
"""Splice-resume test (run on the GPU machine, e.g. through bench/on-aidator).

usage: resume_test.py <qwengine-serve> [out.json]

A follow-up turn whose echoed answer does not re-tokenise to the generated ids used to resume at
the prompt-end snapshot and re-prefill the WHOLE answer. The splice resume keeps the generation-end
state and prefills only the tokens after the echoed answer.

Turn 1 asks (thinking on, greedy). Turn 2 echoes the model's OWN answer (content + reasoning_content,
exactly as the OpenAI layer served it) plus a new question: the template trims the answer, so the
re-tokenisation differs from the generated ids -> the splice must fire (cached ~= the whole prompt,
a "spliced resume" log line). Turn 2-edited sends a FIXED reply instead of the model's answer: the
text no longer matches -> re-prefill like before (cached ~= turn 1's prompt). Turn 2-cold repeats
turn 2's messages after the edited conversation, so the engine re-prefills the answer region: its
output is the reference turn 2 should agree with (the splice keeps the engine's own tokens, so a
trailing-token difference may flip a greedy tie - reported, not required)."""
import json, os, signal, subprocess, sys, time, urllib.request

B = os.path.expanduser("~/Work/basalt-test")
PORT = 8096
SERVE = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/resume-test.json"
MODEL = f"{B}/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"
DFLASH = f"{B}/ckpt/Qwen4-35B-A3B-Dflash2"
FIXED_REPLY = "I have read the log. Ask me about any entry and I will look it up."

DOC = """Field log 7. Each line is one measurement.
""" + "\n".join(
    f"Entry {i:05d}: station S-{i % 7:02d} measured temperature {10.0 + (i % 31) / 2:.1f} "
    f"at {i % 24:02d}:30."
    for i in range(120))

QUESTION = ("\n\nList entries 00040 through 00055, one per line: the entry number, the station "
            "and the value. Then say which of them measured the highest temperature.")


def chat(messages, max_tokens, enable_thinking=True):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "enable_thinking": enable_thinking}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    text, reasoning, timings, usage = [], [], {}, {}
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("timings"):
            timings = d["timings"]
        if d.get("usage"):
            usage = d["usage"]
        ch = d.get("choices") or []
        if ch and ch[0]["delta"].get("content"):
            if first is None:
                first = time.time()
            text.append(ch[0]["delta"]["content"])
        if ch and ch[0]["delta"].get("reasoning_content"):
            reasoning.append(ch[0]["delta"]["reasoning_content"])
    return {"text": "".join(text), "reasoning": "".join(reasoning),
            "ttft": round((first or time.time()) - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens",
                                       timings.get("prompt_n", 0) + timings.get("cache_n", 0)),
            "cached": timings.get("cache_n", 0)}


def wait_loaded(p):
    for _ in range(300):
        if p.poll() is not None:
            return False
        try:
            d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3))
            if d["data"]:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    log_path = f"{OUT}.log"
    log = open(log_path, "w")
    env = dict(os.environ, PATH="/opt/cuda/bin:" + os.environ["PATH"])
    p = subprocess.Popen([SERVE, "--model-dir", MODEL, "--dflash-dir", DFLASH, "--ctx", "131072",
                          "--kv", "k8v8", "--spec", "auto", "--log-level", "debug",
                          "--host", "127.0.0.1",
                          "--port", str(PORT)], stdout=log, stderr=log, env=env,
                         start_new_session=True)
    try:
        if not wait_loaded(p):
            raise RuntimeError(f"server did not load, see {log_path}")
        u1 = {"role": "user", "content": DOC + QUESTION}
        r1 = chat([u1], 1200)
        print(f"turn1 prompt {r1['prompt_tokens']:6d} cached {r1['cached']:6d} "
              f"answer {len(r1['text'])} chars, reasoning {len(r1['reasoning'])} chars", flush=True)
        # Mode A: the client drops reasoning_content (the plain OpenAI client does). The new answer
        # region equals the old answer text after the first </think>; the reasoning stays in the
        # restored KV. lcp == the previous prompt length exactly here.
        rA = chat([u1, {"role": "assistant", "content": r1["text"]},
                   {"role": "user", "content": "And entry 00043?"}], 200)
        print(f"turn2 (no reasoning) prompt {rA['prompt_tokens']:6d} cached {rA['cached']:6d} "
              f"ttft {rA['ttft']:.3f}s answer {rA['text'][:60]!r}", flush=True)
        # Modes B/C: the full echo (content + reasoning_content). The template trims, so the
        # re-tokenisation can differ at the answer's end or mid-answer (a non-canonical BPE parse).
        echo = {"role": "assistant", "content": r1["text"]}
        if r1["reasoning"]:
            echo["reasoning_content"] = r1["reasoning"]
        u2 = {"role": "user", "content": "And entry 00044?"}
        r2 = chat([u1, echo, u2], 200)
        print(f"turn2 (echo)      prompt {r2['prompt_tokens']:6d} cached {r2['cached']:6d} "
              f"ttft {r2['ttft']:.3f}s answer {r2['text'][:60]!r}", flush=True)
        r2e = chat([u1, {"role": "assistant", "content": FIXED_REPLY},
                    {"role": "user", "content": "And entry 00045?"}], 200)
        print(f"turn2 (edited)    prompt {r2e['prompt_tokens']:6d} cached {r2e['cached']:6d} "
              f"ttft {r2e['ttft']:.3f}s answer {r2e['text'][:60]!r}", flush=True)
        r2c = chat([u1, echo, u2], 200)
        print(f"turn2 (cold ref)  prompt {r2c['prompt_tokens']:6d} cached {r2c['cached']:6d} "
              f"ttft {r2c['ttft']:.3f}s answer {r2c['text'][:60]!r}", flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
        log.close()
        time.sleep(3)
    server_log = open(log_path).read()
    spliced_run = os.environ.get("PICKLE_SPLICE_RESUME", "1") == "1"
    n_splices = sum("spliced resume" in l for l in server_log.splitlines())
    ok = True
    checks = []

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        checks.append({"check": name, "pass": bool(cond), "detail": detail})
        print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)

    if spliced_run:
        check("the dropped-reasoning turn splices", "the client dropped the reasoning" in server_log,
              f"{n_splices} splices in the log")
        check("the echo turn reuses the generation end",
              r2["cached"] > 0.7 * r2["prompt_tokens"],
              f"cached {r2['cached']} of {r2['prompt_tokens']}")
        check("the no-reasoning turn reuses the generation end",
              rA["cached"] > 0.7 * rA["prompt_tokens"],
              f"cached {rA['cached']} of {rA['prompt_tokens']}")
        check("spliced turns are faster ttft than the edited turn",
              r2["ttft"] < r2e["ttft"] and rA["ttft"] < r2e["ttft"],
              f"{r2e['ttft']:.3f}s -> echo {r2['ttft']:.3f}s, no-reasoning {rA['ttft']:.3f}s")
    else:
        check("splice off: no spliced resume log", n_splices == 0)
    check("edited answer re-prefills (no splice for it)",
          r2e["cached"] < r2["cached"] or not spliced_run,
          f"edited cached {r2e['cached']} vs echo cached {r2['cached']}")
    check("the echo turn agrees with the cold reference", r2["text"] == r2c["text"],
          "" if r2["text"] == r2c["text"] else
          f"{r2['text'][:80]!r} != {r2c['text'][:80]!r}")
    check("no errors", "error" not in server_log.lower(),
          next((l for l in server_log.splitlines() if "error" in l.lower()), ""))
    json.dump({"turn1": r1, "turn2_no_reasoning": rA, "turn2_echo": r2, "turn2_edited": r2e,
               "turn2_cold": r2c, "checks": checks, "pass": ok}, open(OUT, "w"), indent=1)
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()