#!/usr/bin/env python3
"""Draft acceptance per model: tokens accepted per verify step for the bench's speed prompts.
usage: bench/accept.py '{"label": "ckpt-dir-name", ...}'   (run on the GPU machine; starts its own server on :8096)"""
import json, os, subprocess, sys, time, urllib.request, signal
sys.path.insert(0, os.path.dirname(__file__))
B = os.path.expanduser("~/Work/basalt-test")
SERVE = os.path.join(os.path.dirname(__file__), "..", "build", "apps", "qwengine-serve")
PORT = 8096
PROMPTS = {
    "svg": ("Generate an SVG of a pelican riding a bicycle. Output only the SVG code.", 1500),
    "codegen": ("Write a complete Python command-line todo app with add, list, done and delete commands, stored in a JSON file.", 1200),
    "chat": ("Explain to a friend, casually, why the sky is blue and sunsets are red.", 500),
    "prose": ("Write a 700-word short story about a lighthouse keeper who finds a message in a bottle.", 1000),
}

def stream(prompt, mt):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt,
            "temperature": 0, "stream": True, "enable_thinking": False}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    last = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                if "timings" in d: last = d["timings"]
    return last

out = {}
for label, stem in json.loads(sys.argv[1]).items():
    p = subprocess.Popen([SERVE, "--model-dir", f"{B}/ckpt/{stem}", "--dflash-dir", f"{B}/ckpt/Qwen4-35B-A3B-Dflash2",
                          "--ctx", "32768", "--kv", "k8v8", "--spec", "auto", "--host", "127.0.0.1", "--port", str(PORT)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                         env=dict(os.environ, PICKLE_LOOP_GUARD="0"))
    try:
        for _ in range(300):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2); break
            except Exception: time.sleep(1)
        stream("Hi", 8)
        row = {}
        for k, (q, mt) in PROMPTS.items():
            t = stream(q, mt)
            row[k] = {x: t.get(x) for x in ("predicted_n", "draft_n", "draft_n_accepted", "predicted_per_second")}
        out[label] = row
        print(label, json.dumps(row), flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60); time.sleep(5)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "accept.json"), "w"), indent=1)
