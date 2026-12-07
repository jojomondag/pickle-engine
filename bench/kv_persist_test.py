#!/usr/bin/env python3
"""KV persistence across a restart (PICKLE_KV_PERSIST): exactness and time to first token.

usage: bench/kv_persist_test.py SERVE_BIN [--sizes 100000,150000] [--file PATH]

For each size: a synthetic conversation (repo source as a document, ~size tokens) gets turn 1 and a
greedy turn 2 on a persisting server (warm reference); the server is stopped (SIGTERM, it saves)
and started again (it loads), and turn 2 is asked again: the answer must be token-identical and
the server line must show the prefix reused. A server without persistence answers turn 2 cold for
the comparison. Prints TTFT warm / after restart (on) / after restart (off), save/load time, file size.
"""
import argparse, glob, json, os, re, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dry_replay as dr  # noqa: E402

LINE = re.compile(r"done prompt=(\d+) reused=(\d+) completion=(\d+).*?ttft=([\d.]+)s prefill=([\d.]+)s")


def doc(chars, salt):
    root = os.path.join(HERE, "..", "src")
    parts, n = [f"Document {salt}.\n"], 0
    for p in sorted(glob.glob(os.path.join(root, "**", "*.*"), recursive=True)):
        if salt == "B":
            p = p  # same files, other order below
        try:
            t = open(p, errors="replace").read()
        except OSError:
            continue
        parts.append(f"\n=== {os.path.relpath(p, root)} ===\n{t}")
        n += len(t)
        if n >= chars:
            break
    if salt == "B":
        parts = [parts[0]] + parts[1:][::-1]
    return "".join(parts)[:chars]


def ask(messages):
    r = dr.post({"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": 48, "temperature": 0,
                 "enable_thinking": False}, timeout=600)
    return r["choices"][0]["message"].get("content") or ""


def last_line(log):
    lines = [l for l in open(log).read().splitlines() if "done prompt=" in l]
    m = LINE.search(lines[-1])
    return {"prompt": int(m[1]), "reused": int(m[2]), "ttft": float(m[4]), "prefill": float(m[5])}


def grep_ms(log, what):
    m = re.findall(what + r".*? in (\d+) ms", open(log).read())
    return int(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve")
    ap.add_argument("--sizes", default="100000,150000")
    ap.add_argument("--spec", default="auto", help="none: no speculation (width-independent greedy check)")
    ap.add_argument("--file", default=os.path.expanduser("~/scratch/sup4/kv-persist-test.bin"))
    a = ap.parse_args()
    dr.CTX = 262144
    dr.SPEC = a.spec
    on = {"PICKLE_KV_PERSIST": "1", "PICKLE_KV_PERSIST_PATH": a.file}
    out = {}
    if os.path.exists(a.file):
        os.remove(a.file)
    convs = {}
    for size, salt in zip([int(s) for s in a.sizes.split(",")], "AB"):
        text = doc(int(size * 3.4), salt)
        m1 = [{"role": "user", "content": text + "\n\nIn one sentence: what is this document about?"}]
        convs[size] = m1
    logs = []
    def start(env, tag):
        log = f"{a.file}.{tag}.log"
        logs.append(log)
        t = time.time()
        p = dr.start_server(a.serve, env, log)
        return p, log, time.time() - t
    def stop(p):
        t = time.time()
        dr.stop_server(p)
        return time.time() - t
    sizes = list(convs)
    p, log, _ = start(on, "s1")
    try:
        for i, size in enumerate(sizes):
            if i > 0:  # restarted server: check the previous size, then build this one
                pass
            m1 = convs[size]
            a1 = ask(m1)
            l1 = last_line(log)
            m2 = m1 + [{"role": "assistant", "content": a1},
                       {"role": "user", "content": "Name three file names that appear in the document."}]
            convs[size] = m2
            a2 = ask(m2)
            out[size] = {"turn1": l1, "warm": last_line(log), "answer_warm": a2}
            st = stop(p)
            out[size]["stop_seconds"] = round(st, 1)
            out[size]["save_ms"] = grep_ms(log, "kv persist: saved")
            out[size]["file_gib"] = round(os.path.getsize(a.file) / 2**30, 2) if os.path.exists(a.file) else None
            p, log, _ = start(on, f"s{i + 2}")
            out[size]["load_ms"] = grep_ms(log, "kv persist: loaded")
            a2r = ask(m2)
            out[size]["restart_on"] = last_line(log)
            out[size]["identical"] = a2r == a2
            print(json.dumps({size: out[size]}), flush=True)
        stop(p)
        p, log, _ = start({}, "off")
        for size in sizes:
            a2c = ask(convs[size])
            out[size]["restart_off"] = last_line(log)
            out[size]["identical_off"] = a2c == out[size]["answer_warm"]
    finally:
        dr.stop_server(p)
    for size in sizes:
        o = out[size]
        print(f"{size}: prompt {o['warm']['prompt']}  TTFT warm {o['warm']['ttft']:.3f}s  after restart ON "
              f"{o['restart_on']['ttft']:.3f}s (reused {o['restart_on']['reused']})  OFF {o['restart_off']['ttft']:.3f}s "
              f"(reused {o['restart_off']['reused']})  identical on={o['identical']} off={o['identical_off']}  "
              f"save {o['save_ms']} ms  load {o['load_ms']} ms  stop {o['stop_seconds']} s  file {o['file_gib']} GiB")
    json.dump(out, open(a.file + ".result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
