#!/usr/bin/env python3
"""Greedy output + block-selection parity of one qwengine-serve run (eager, QW_SEL_DUMP).

Starts the server with --no-cuda-graph and QW_SEL_DUMP=<out>.sel, sends a long prompt (real
varied filler from bench/longqa.py, sized in characters) followed by a few questions, greedy,
and writes the answers to <out>.json. Two runs compare with:
  python3 bench/tier_parity.py --compare A B     (texts equal? + bench/sel_compare.py on the dumps)

usage: bench/tier_parity.py --binary S --out results/x [--ctx 262144] [--chars 700000]
       [--env PICKLE_RAM_KV=1 ...]
"""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longqa  # noqa: E402

QUESTIONS = [
    "In one sentence, what does the keeper do every morning?",
    "What was fact 2 in the log above? Answer with just the locker number.",
    "What is the log entry number on the last line of the log above? Answer with just the number.",
]


def run(a):
    out_json, out_sel = a.out + ".json", a.out + ".sel"
    if os.path.exists(out_sel):
        os.remove(out_sel)
    env = dict(os.environ)
    env["QW_SEL_DUMP"] = out_sel
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = [a.binary, "--model-dir", longqa.MODEL, "--dflash-dir", longqa.DFLASH, "--ctx", str(a.ctx),
           "--prefill-chunk", "4096", "--kv", a.kv, "--spec", a.spec, "--no-cuda-graph",
           "--host", "127.0.0.1", "--port", str(a.port)]
    log = open(a.out + ".log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    res = {"binary": a.binary, "env": a.env, "ctx": a.ctx, "chars": a.chars, "answers": []}
    try:
        err = longqa.wait_ready(a.port, proc, a.out + ".log", 600)
        if err:
            res["error"] = err
            return res
        prompt = longqa.build_prompt(a.chars)
        for q in QUESTIONS:
            t0 = time.time()
            r = longqa.ask_stream(a.port, prompt + "\n\n" + q, mt=a.max_tokens, timeout=900)
            r["wall"] = time.time() - t0
            res["answers"].append(r)
            print(f"  {r['prompt_tokens']} tok ttft {r['ttft']:.2f}s decode {r['decode_tps']:.1f} tok/s: "
                  f"{r['text'][:80]!r}", flush=True)
    finally:
        longqa.stop_server(proc, log)
        json.dump(res, open(out_json, "w"), indent=1)
    return res


def compare(a_path, b_path):
    A = json.load(open(a_path + ".json"))
    B = json.load(open(b_path + ".json"))
    ta = [x["text"] for x in A["answers"]]
    tb = [x["text"] for x in B["answers"]]
    print("texts equal:", ta == tb, f"({len(ta)} vs {len(tb)} answers)")
    for i, (x, y) in enumerate(zip(ta, tb)):
        if x != y:
            print(f"  answer {i} differs:\n    A {x[:200]!r}\n    B {y[:200]!r}")
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "sel_compare.py"), a_path + ".sel", b_path + ".sel"])
    sa, sb = os.path.getsize(a_path + ".sel"), os.path.getsize(b_path + ".sel")
    print("sel bytes", sa, sb, "IDENTICAL FILES" if sa == sb and open(a_path + ".sel", "rb").read() ==
          open(b_path + ".sel", "rb").read() else "files differ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary")
    ap.add_argument("--out")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--chars", type=int, default=700000)
    ap.add_argument("--kv", default="k8v8")
    ap.add_argument("--spec", default="auto", help="none: no speculation (verify width is timing-adaptive "
                                                  "under auto, so dumps of two runs can differ in T only)")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        run(a)


if __name__ == "__main__":
    main()
