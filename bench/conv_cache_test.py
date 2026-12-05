#!/usr/bin/env python3
"""Multi-conversation prompt cache test (run on the GPU machine, e.g. through bench/on-aidator).

usage: conv_cache_test.py <qwengine-serve> [out.json]

Starts the server three times (cache off = cold reference, cache on, cache on with a small
budget) and runs the same request sequences at temperature 0:
  aba     conversation A (~20k tokens), unrelated short prompt B, A + a new user turn
  shared  long system prompt + question, a side request with the same system prompt, the
          conversation's next turn
  rotate  four ~6k-token conversations rotating (with follow-up turns) under the small budget
Checks: every output equals the cache-off output of the same request (exactness), the third
request of aba reuses most of A, eviction happens without errors, and the cache never holds more
than its budget (server log)."""
import json, os, random, re, signal, subprocess, sys, time, urllib.request

B = os.path.expanduser("~/Work/basalt-test")
PORT = 8096
SERVE = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/conv-cache-test.json"
MODEL = f"{B}/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"
DFLASH = f"{B}/ckpt/Qwen4-35B-A3B-Dflash2"
SMALL_GIB = "1.0"


def document(seed, records):
    rng = random.Random(seed)
    cities = ["Malmo", "Lund", "Umea", "Kiruna", "Visby", "Gavle", "Boras", "Kalmar", "Falun", "Lulea"]
    kinds = ["temperature", "humidity", "wind speed", "pressure", "rainfall"]
    lines = [f"Field log {seed}. Each line is one measurement."]
    for i in range(records):
        lines.append(f"Entry {i:05d}: station {rng.choice(cities)}-{rng.randint(1, 99)} measured "
                     f"{rng.choice(kinds)} {rng.randint(0, 9999) / 10:.1f} at {rng.randint(0, 23):02d}:"
                     f"{rng.randint(0, 59):02d}.")
    return "\n".join(lines)


def user(text):
    return {"role": "user", "content": text}


def chat(messages, max_tokens=160):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "enable_thinking": False}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = []; timings = {}; usage = {}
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
    return {"text": "".join(text), "ttft": round((first or time.time()) - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0) + timings.get("cache_n", 0)),
            "cached": timings.get("cache_n", 0)}


FIXED_REPLY = "I have read the log. Ask me about any entry and I will look it up."


def scenarios():
    doc_a = document(1, 900)       # ~20k tokens
    doc_s = document(2, 400)       # ~12k-token system prompt
    doc_x = document(3, 250)       # ~7k tokens only in the conversation's first user turn
    doc_l = document(4, 3300)      # ~100k tokens
    a1 = [user(doc_a + "\n\nWhich station measured entry 00042, and what was the value?")]
    a2 = a1 + [{"role": "assistant", "content": FIXED_REPLY},
               user("Now list the stations of entries 01000 to 01004 with their values.")]
    b = [user("Write a haiku about a lighthouse in winter.")]
    l1 = [user(doc_l + "\n\nWhich station measured entry 00042, and what was the value?")]
    l2 = l1 + [{"role": "assistant", "content": FIXED_REPLY}, user("And entry 03000?")]
    s1 = [{"role": "system", "content": doc_s}, user(doc_x + "\n\nWhat did entry 00100 of the second log measure?")]
    side = [{"role": "system", "content": doc_s}, user("Give this conversation a title of at most six words.")]
    s2 = s1 + [{"role": "assistant", "content": FIXED_REPLY}, user("And entry 00900?")]
    convs = [document(10 + i, 270) for i in range(4)]   # ~6k tokens each
    c = [[user(d + f"\n\nSummarize entry 0000{i} in one sentence.")] for i, d in enumerate(convs)]
    c2 = [m + [{"role": "assistant", "content": FIXED_REPLY}, user("What is the last entry?")] for m in c]
    c3 = [m + [{"role": "assistant", "content": FIXED_REPLY}, user("Which city appears most often?")] for m in c2]
    return {
        "aba": [("A", a1), ("B", b), ("A2", a2)],
        "aa": [("A", a1), ("A2", a2)],
        "long": [("L", l1), ("B", b), ("L2", l2)],   # in-place SessionStore reuse (no switch), cache off
        "shared": [("S1", s1), ("side", side), ("S2", s2)],
        "rotate": [("C0", c[0]), ("C1", c[1]), ("C2", c[2]), ("C3", c[3]), ("C2'", c2[2]), ("C3'", c2[3]),
                   ("C0'", c2[0]), ("C1'", c2[1]), ("C3''", c3[3]), ("C0''", c3[0])],
    }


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


def run(label, gib, names):
    log_path = f"{OUT}.{label}.log"
    log = open(log_path, "w")
    env = dict(os.environ, PATH="/opt/cuda/bin:" + os.environ["PATH"])
    p = subprocess.Popen([SERVE, "--model-dir", MODEL, "--dflash-dir", DFLASH, "--ctx", "131072", "--kv", "k8v8",
                          "--spec", "auto", "--conversation-cache-gib", gib, "--host", "127.0.0.1",
                          "--port", str(PORT)], stdout=log, stderr=log, env=env, start_new_session=True)
    out = {}
    try:
        if not wait_loaded(p):
            raise RuntimeError(f"{label}: server did not load, see {log_path}")
        all_scen = scenarios()
        for name in names:
            out[name] = []
            for tag, messages in all_scen[name]:
                r = chat(messages)
                r["tag"] = tag
                out[name].append(r)
                print(f"[{label}] {name:6s} {tag:5s} prompt {r['prompt_tokens']:6d} cached {r['cached']:6d} "
                      f"ttft {r['ttft']:.3f}s  {r['text'][:60]!r}", flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
        log.close()
        time.sleep(3)
    return out, open(log_path).read()


def main():
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    names = ["aba", "shared", "rotate", "aa", "long"]
    cold, _ = run("off", "0", names)
    warm, warm_log = run("on", "16", ["aba", "shared", "long"])
    small, small_log = run("small", SMALL_GIB, ["rotate"])
    ok = True
    report = {"cold": cold, "on": warm, "small": small, "checks": []}

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        report["checks"].append({"check": name, "pass": bool(cond), "detail": detail})
        print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)

    for run_label, res in (("on", warm), ("small", small)):
        for name, reqs in res.items():
            for r, ref in zip(reqs, cold[name]):
                check(f"exact {run_label}/{name}/{r['tag']}", r["text"] == ref["text"],
                      "" if r["text"] == ref["text"] else f"{r['text'][:80]!r} != {ref['text'][:80]!r}")
    a2, a2_cold = warm["aba"][2], cold["aba"][2]
    check("cold A2 == in-place reuse A2 (cache off)", a2_cold["text"] == cold["aa"][1]["text"],
          f"in-place cached {cold['aa'][1]['cached']}")
    check("restored A2 == in-place reuse A2", a2["text"] == cold["aa"][1]["text"])
    check("aba restore reuses as much as in-place reuse", a2["cached"] >= cold["aa"][1]["cached"] > 0,
          f"cached {a2['cached']} of A {warm['aba'][0]['prompt_tokens']} (in-place {cold['aa'][1]['cached']}, "
          f"cold after B {a2_cold['cached']})")
    l2, l2_cold = warm["long"][2], cold["long"][2]
    check("long restore", l2["cached"] > 0.8 * l2["prompt_tokens"] and l2["ttft"] < l2_cold["ttft"],
          f"prompt {l2['prompt_tokens']} cached {l2['cached']} (cold {l2_cold['cached']}); "
          f"ttft {l2_cold['ttft']:.3f}s -> {l2['ttft']:.3f}s")
    check("aba ttft faster", a2["ttft"] < a2_cold["ttft"], f"{a2_cold['ttft']:.3f}s -> {a2['ttft']:.3f}s")
    s2, s2_cold = warm["shared"][2], cold["shared"][2]
    check("shared restore reuses S1", s2["cached"] > s2_cold["cached"],
          f"cached {s2['cached']} (cold {s2_cold['cached']}); ttft {s2_cold['ttft']:.3f}s -> {s2['ttft']:.3f}s")
    check("small budget evicts", "evicted a parked conversation" in small_log)
    for label, text in (("on", warm_log), ("small", small_log)):
        held = [(float(h), float(b)) for h, b in re.findall(r"held ([0-9.]+) GiB of ([0-9.]+) GiB", text)]
        check(f"budget respected ({label})", held and all(h <= b + 1e-9 for h, b in held),
              f"max held {max((h for h, _ in held), default=0):.3f} GiB of {held[0][1] if held else '?'}")
        check(f"no errors ({label})", not re.search(r"\b(error|failed|exception)\b", text, re.I))
    report["pass"] = ok
    json.dump(report, open(OUT, "w"), indent=1)
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
