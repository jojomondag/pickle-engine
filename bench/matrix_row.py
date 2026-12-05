#!/usr/bin/env python3
"""One row of the engine matrix in PROGRESS.md, measured on the desktop: answer quality (20 exact-answer
questions, 5 executed code tasks), decode tok/s on four prompts (mean of two runs each, temperature 0,
thinking off) and prefill tok/s on a 16k-token prompt. About 30 s per model.

It stops Fast Friend's server first (one big model fits on the GPU) and does not start it again:
run `basalt-serve start` afterwards.

usage: matrix_row.py '{"OpenUncensored": "Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"}' [lact-profile]
env:   QE_BIN      engine binary (default ~/Work/pickle-engine-release/build/apps/qwengine-serve)
       MATRIX_OUT  result json (default ~/Work/basalt-test/now-pickle.json)"""
import json, os, re, signal, statistics, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

B = os.path.expanduser("~/Work/basalt-test")
PORT = 8094
PACKS = json.loads(sys.argv[1])
PROFILE = sys.argv[2] if len(sys.argv) > 2 else "serve"
OUT = os.environ.get("MATRIX_OUT") or f"{B}/now-pickle.json"
QE_BIN = os.environ.get("QE_BIN") or os.path.expanduser("~/Work/pickle-engine-release/build/apps/qwengine-serve")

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
FILLER = ("The history of the lighthouse goes back to ancient times, when fires were lit on hilltops to guide ships. "
          "Later, towers were built with lamps and lenses that could be seen from far away. ") * 400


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


def bench(label, stem):
    subprocess.run([os.path.expanduser("~/.local/bin/basalt-serve"), "stop"], capture_output=True)
    subprocess.run([os.path.expanduser("~/.local/bin/pi-qwen"), "--stop"], capture_output=True)
    # The loop guard stays off: a bench measures what the model writes, to its last token.
    env = dict(os.environ, PICKLE_LOOP_GUARD="0", PATH=f"{B}/venv/bin:/opt/cuda/bin:" + os.environ["PATH"])
    log = open(f"{B}/qe-bench-{label}.log", "w")
    p = subprocess.Popen([QE_BIN, "--model-dir", f"{B}/ckpt/{stem}", "--dflash-dir", f"{B}/ckpt/Qwen4-35B-A3B-Dflash2", "--ctx", "32768", "--prefill-chunk", "4096", "--kv", "k8v8", "--spec", "auto", "--host", "127.0.0.1", "--port", str(PORT)],
                         stdout=log, stderr=log, env=env, start_new_session=True)
    res = {"pack": stem}
    try:
        if not wait_loaded(p):
            res["error"] = "did not load"
            return res
        subprocess.run(["lact", "cli", "profile", "set", PROFILE], capture_output=True)
        time.sleep(2)
        with ThreadPoolExecutor(1) as ex:
            qa = list(ex.map(lambda x: bool(re.search(x[1], ask(x[0]), re.I)), QA))
            code = list(ex.map(lambda x: run_code(ask(x[0], 800), x[1]), CODE))
        res["qa"] = sum(qa); res["code"] = sum(code)
        for k, (prompt, mt) in SPEED.items():
            runs = [stream_speed(prompt, mt) for _ in range(2)]
            res[k] = round(statistics.median(r["decode"] for r in runs))
        res["mem_clock"] = subprocess.run(["nvidia-smi", "--query-gpu=clocks.mem", "--format=csv,noheader"],
                                          capture_output=True, text=True).stdout.strip()
        res["profile_after"] = subprocess.run(["lact", "cli", "profile", "get"], capture_output=True, text=True).stdout.strip()
        pf = stream_speed("Summarize this text in one sentence:\n\n" + FILLER, 30)
        res["prefill"] = round(pf["prompt_tokens"] / pf["ttft"]) if pf["ttft"] else 0
        res["prefill_tokens"] = pf["prompt_tokens"]
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
        time.sleep(5)
    return res


results = json.load(open(OUT)) if os.path.exists(OUT) else {}
for label, stem in PACKS.items():
    r = bench(label, stem)
    results[label] = r
    json.dump(results, open(OUT, "w"), indent=1)
    if "error" in r:
        print(f"{label:16s} ERROR {r['error']}", flush=True)
    else:
        print(f"{label:16s} QA {r['qa']}/{len(QA)}  code {r['code']}/{len(CODE)}  svg {r['svg']}  code-gen {r["codegen"]}"
              f"  chat {r['chat']}  prose {r['prose']}  prefill {r['prefill']} tok/s  mem {r['mem_clock']} profile {r['profile_after']}", flush=True)
subprocess.run(["lact", "cli", "profile", "set", "Default"], capture_output=True)
print("BENCH_DONE", flush=True)
