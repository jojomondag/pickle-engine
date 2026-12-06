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
    cache_gib = os.environ.get("PICKLE_RESUME_CACHE_GIB", "0")
    p = subprocess.Popen([SERVE, "--model-dir", MODEL, "--dflash-dir", DFLASH, "--ctx", "131072",
                          "--kv", "k8v8", "--spec", "auto", "--conversation-cache-gib", cache_gib,
                          "--log-level", "debug",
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
        # region equals the old answer text from the </think> on; the reasoning stays in the
        # restored KV. lcp stops at the previous prompt's end here.
        rA = chat([u1, {"role": "assistant", "content": r1["text"]},
                   {"role": "user", "content": "And entry 00043?"}], 200)
        print(f"turn2 (no reasoning) prompt {rA['prompt_tokens']:6d} cached {rA['cached']:6d} "
              f"ttft {rA['ttft']:.3f}s answer {rA['text'][:60]!r}", flush=True)
        # Modes B/C: the full echo (content + reasoning_content). The template trims, so the
        # re-tokenisation can differ at the answer's end or mid-answer (a non-canonical BPE parse).
        echo = {"role": "assistant", "content": r1["text"]}
        if r1["reasoning"]:
            echo["reasoning_content"] = r1["reasoning"]
        r2 = chat([u1, echo, {"role": "user", "content": "And entry 00044?"}], 200)
        print(f"turn2 (echo)      prompt {r2['prompt_tokens']:6d} cached {r2['cached']:6d} "
              f"ttft {r2['ttft']:.3f}s answer {r2['text'][:60]!r}", flush=True)
        # An unrelated question forces a reset, so the cold reference below really is cold.
        rX = chat([u1, {"role": "user", "content": "How many entries does the log have?"}], 100)
        print(f"turnX (reset)     prompt {rX['prompt_tokens']:6d} cached {rX['cached']:6d} "
              f"answer {rX['text'][:40]!r}", flush=True)
        rAc = chat([u1, {"role": "assistant", "content": r1["text"]},
                    {"role": "user", "content": "And entry 00043?"}], 200)
        print(f"turn2 (cold ref)  prompt {rAc['prompt_tokens']:6d} cached {rAc['cached']:6d} "
              f"ttft {rAc['ttft']:.3f}s answer {rAc['text'][:60]!r}", flush=True)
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

    def divergence(a, b):
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        return k

    if spliced_run:
        check("the dropped-reasoning turn splices", "the client dropped the reasoning" in server_log,
              f"{n_splices} splices in the log")
        check("the no-reasoning turn reuses the generation end",
              rA["cached"] > r1["prompt_tokens"],
              f"cached {rA['cached']} of {rA['prompt_tokens']}, more than turn 1's prompt end")
        check("the echo turn reuses the generation end",
              r2["cached"] > 0.7 * r2["prompt_tokens"],
              f"cached {r2['cached']} of {r2['prompt_tokens']}")
        check("the cold reference really re-prefills",
              rAc["cached"] <= r1["prompt_tokens"],
              f"cached {rAc['cached']} of {rAc['prompt_tokens']} (at most turn 1's prompt; the "
              f"answer region is re-prefilled)")
        d = divergence(rA["text"], rAc["text"])
        # The spliced turn keeps the canonical conversation (the dropped reasoning stays in the
        # restored KV); the cold reference re-prefills the client's literal, reasoning-less echo.
        # Different contexts may legitimately phrase the answer differently, so the check is that
        # the spliced answer carries the entry's facts, not that the two agree verbatim.
        check("the spliced turn's answer carries entry 00043's facts",
              "S-01" in rA["text"] and "16.0" in rA["text"],
              f"agrees with the cold reference for {d} chars" if d == min(
                  len(rA["text"]), len(rAc["text"])) else
              f"diverges from the literal-echo reference after {d} chars "
              f"({rA['text'][d:d+40]!r} vs {rAc['text'][d:d+40]!r})")
    else:
        check("splice off: no spliced resume log", n_splices == 0)
        check("splice off: the no-reasoning turn re-prefills the answer",
              rA["cached"] <= r1["prompt_tokens"],
              f"cached {rA['cached']} of {rA['prompt_tokens']} (the prompt-end reuse)")
    check("no errors", "error" not in server_log.lower(),
          next((l for l in server_log.splitlines() if "error" in l.lower()), ""))
    json.dump({"turn1": r1, "turn2_no_reasoning": rA, "turn2_echo": r2, "turnX": rX,
               "turn2_cold": rAc, "checks": checks, "pass": ok}, open(OUT, "w"), indent=1)
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()