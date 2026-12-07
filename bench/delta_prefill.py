#!/usr/bin/env python3
"""Small-delta prefill at depth: where a warm turn's time-to-first-token goes.

usage: delta_prefill.py <qwengine-serve> --depth 120000 --rounds 4 --deltas 100,400,1500
                        [--out results/delta-prefill-<tag>.json] [--prefill-profile] [--port 8097]

Starts qwengine-serve with Fast Friend's flags (basalt-serve), sends one synthetic conversation of
about --depth tokens (a non-private measurement log), then --rounds x len(--deltas) follow-up turns.
Each turn appends the model's own previous answer (as a client does) plus a new user message of
about <delta> tokens of tool-log text, temperature 0, max_tokens --max-tokens, thinking off.
The server runs with PICKLE_TURN_PROF=1; per turn the script reports the engine's phase times from
the "turnprof" log line (prep = render+tokenise, reuse = cache lookup/restore, prefill, first =
first-token pass, feed_snap = prompt-end snapshot after the first token) plus client TTFT.
--prefill-profile also sets PICKLE_PREFILL_PROFILE=1 (CUDA-event phases per prefill chunk; it syncs
per phase, so its times are only a breakdown, not the speed). Generated texts are stored so two
binaries can be compared for bit-identical greedy output (--compare a.json b.json).
"""
import argparse, json, os, random, re, signal, subprocess, sys, time, urllib.request

B = os.path.expanduser("~/Work/basalt-test")
MODEL = f"{B}/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"
DFLASH = f"{B}/ckpt/Qwen4-35B-A3B-Dflash2"

CITIES = ["Malmo", "Lund", "Umea", "Kiruna", "Visby", "Gavle", "Boras", "Kalmar", "Falun", "Lulea"]
KINDS = ["temperature", "humidity", "wind speed", "pressure", "rainfall"]
FILES = ["src/core/arena.cpp", "src/io/reader.cpp", "src/net/socket.cpp", "lib/util/strings.h",
         "tests/test_cache.cpp", "tools/gen_table.py", "src/model/layer.cu", "docs/notes.md"]


def document(seed, records):
    rng = random.Random(seed)
    lines = [f"Field log {seed}. Each line is one measurement."]
    for i in range(records):
        lines.append(f"Entry {i:05d}: station {rng.choice(CITIES)}-{rng.randint(1, 99)} measured "
                     f"{rng.choice(KINDS)} {rng.randint(0, 9999) / 10:.1f} at {rng.randint(0, 23):02d}:"
                     f"{rng.randint(0, 59):02d}.")
    return "\n".join(lines)


def tool_log(seed, approx_tokens):
    """Synthetic build/grep output, about 14 tokens per line."""
    rng = random.Random(seed)
    lines = [f"$ make test  # run {seed}"]
    for i in range(max(1, approx_tokens // 14)):
        f = rng.choice(FILES)
        lines.append(f"{f}:{rng.randint(1, 900)}: {rng.choice(['ok', 'warning', 'note', 'passed'])} "
                     f"case_{rng.randint(0, 9999)} {rng.randint(1, 999)}ms")
    return "\n".join(lines)


def chat(port, messages, max_tokens):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "enable_thinking": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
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
        if ch and (ch[0]["delta"].get("content") or ch[0]["delta"].get("reasoning_content")):
            if first is None:
                first = time.time()
            text.append(ch[0]["delta"].get("content") or "")
    t1 = time.time()
    return {"text": "".join(text), "ttft_ms": round(((first or t1) - t0) * 1e3, 2),
            "total_ms": round((t1 - t0) * 1e3, 2),
            "prompt_tokens": usage.get("prompt_tokens", 0), "cached": timings.get("cache_n", 0),
            "prompt_ms": timings.get("prompt_ms", 0.0)}


def wait_loaded(p, port):
    for _ in range(300):
        if p.poll() is not None:
            return False
        try:
            d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3))
            if d["data"]:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


TP = re.compile(r"turnprof n=(\d+) reused=(\d+) delta=(\d+) prep=([\d.]+)ms queue=([\d.]+)ms "
                r"reuse=([\d.]+)ms prefill=([\d.]+)ms first=([\d.]+)ms feed_snap=([\d.]+)ms "
                r"ttft_engine=([\d.]+)ms")


def parse_turnprof(text):
    out = []
    for m in TP.finditer(text):
        v = m.groups()
        out.append({"n": int(v[0]), "reused": int(v[1]), "delta": int(v[2]), "prep_ms": float(v[3]),
                    "queue_ms": float(v[4]), "reuse_ms": float(v[5]), "prefill_ms": float(v[6]),
                    "first_ms": float(v[7]), "feed_snap_ms": float(v[8]), "ttft_engine_ms": float(v[9])})
    return out


def parse_prefill_prof(text):
    """Per request: list of chunks, each a dict phase -> summed us."""
    chunks = []
    cur = None
    for line in text.splitlines():
        if "[prefill-prof] chunk phases" in line:
            cur = {}
            chunks.append(cur)
        elif "[prefill-prof] TOTALS" in line:
            cur = None
        elif cur is not None and line.startswith("[prefill-prof]   "):
            parts = line.split()
            host = parts[-1] == "(host)"
            val = float(parts[-2] if host else parts[-1])
            name = parts[1] + (" (host)" if host else "")
            cur[name] = cur.get(name, 0.0) + val
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve")
    ap.add_argument("--depth", type=int, default=30000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--deltas", default="100,400,1500")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--out", default="results/delta-prefill.json")
    ap.add_argument("--prefill-profile", action="store_true")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VALUE for the server")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()

    if a.compare:
        ra, rb = (json.load(open(f)) for f in a.compare)
        ta = [t["text"] for t in ra["turns"]]; tb = [t["text"] for t in rb["turns"]]
        same = ta == tb and ra["first"]["text"] == rb["first"]["text"]
        for i, (x, y) in enumerate(zip(ta, tb)):
            if x != y:
                print(f"turn {i} differs: {x[:80]!r} != {y[:80]!r}")
        print("IDENTICAL" if same else "DIFFERENT", f"({len(ta)} turns + first)")
        sys.exit(0 if same else 1)

    deltas = [int(x) for x in a.deltas.split(",")]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    log_path = a.out + ".log"
    log = open(log_path, "w")
    env = dict(os.environ, PATH="/opt/cuda/bin:" + os.environ["PATH"], PICKLE_TURN_PROF="1")
    if a.prefill_profile:
        env["PICKLE_PREFILL_PROFILE"] = "1"
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = [a.serve, "--model-dir", MODEL, "--dflash-dir", DFLASH, "--ctx", "262144", "--prefill-chunk", "4096",
           "--kv", "k8v8", "--spec", "auto", "--default-thinking-budget", "8192", "--snapshots", "16",
           "--log-stats-interval-ms", "0", "--host", "127.0.0.1", "--port", str(a.port)]
    p = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
    res = {"cmd": cmd, "depth": a.depth, "deltas": deltas, "turns": []}
    try:
        if not wait_loaded(p, a.port):
            raise RuntimeError(f"server did not load, see {log_path}")
        records = max(10, int(a.depth / 31.3))
        doc = document(1, records)
        msgs = [{"role": "system", "content": "You are a careful assistant. Answer in one short sentence."},
                {"role": "user", "content": doc + "\n\nWhich station measured entry 00042, and what was the value?"}]
        r = chat(a.port, msgs, a.max_tokens)
        res["first"] = r
        print(f"first: prompt {r['prompt_tokens']} cached {r['cached']} prompt_ms {r['prompt_ms']:.0f} "
              f"ttft {r['ttft_ms']:.0f}ms {r['text'][:50]!r}", flush=True)
        last = r
        i = 0
        for rnd in range(a.rounds):
            for d in deltas:
                i += 1
                msgs = msgs + [{"role": "assistant", "content": last["text"]},
                               {"role": "user", "content": tool_log(1000 + i, d) +
                                f"\n\nWhat was the slowest case above? Reply in one line."}]
                r = chat(a.port, msgs, a.max_tokens)
                r["target_delta"] = d
                res["turns"].append(r)
                last = r
                print(f"turn {i:2d} d~{d:5d}: prompt {r['prompt_tokens']} cached {r['cached']} "
                      f"prompt_ms {r['prompt_ms']:.1f} ttft {r['ttft_ms']:.1f}ms {r['text'][:40]!r}", flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        log.close()
    text = open(log_path).read()
    tp = parse_turnprof(text)
    tp = tp[-(len(res["turns"]) + 1):]  # drop the server's warm-up request
    if len(tp) == len(res["turns"]) + 1:
        res["first"]["prof"] = tp[0]
        for t, x in zip(res["turns"], tp[1:]):
            t["prof"] = x
    if a.prefill_profile:
        res["prefill_chunks"] = parse_prefill_prof(text)
    json.dump(res, open(a.out, "w"), indent=1)

    # Summary per target delta (warm turns only, first round dropped when rounds > 1).
    print("\nper turn: delta reused | prep reuse prefill first feed_snap | engine_ttft client_ttft | tok/s")
    for t in res["turns"]:
        x = t.get("prof", {})
        if not x:
            continue
        print(f"  {x['delta']:5d} {x['reused']:7d} | {x['prep_ms']:6.2f} {x['reuse_ms']:6.2f} {x['prefill_ms']:7.2f} "
              f"{x['first_ms']:6.2f} {x['feed_snap_ms']:6.2f} | {x['ttft_engine_ms']:7.2f} {t['ttft_ms']:7.2f} | "
              f"{x['delta'] / max(1e-9, x['prefill_ms']) * 1e3:7.0f}")
    print("\nmedians by target delta (rounds after the first):")
    for d in deltas:
        rows = [t["prof"] | {"client": t["ttft_ms"]} for t in res["turns"] if t["target_delta"] == d and "prof" in t]
        if len(rows) > 1:
            rows = rows[1:]
        if not rows:
            continue
        med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2]
        print(f"  d~{d:5d}: delta {med('delta'):5d} prep {med('prep_ms'):.2f} reuse {med('reuse_ms'):.2f} "
              f"prefill {med('prefill_ms'):.2f} first {med('first_ms'):.2f} feed_snap {med('feed_snap_ms'):.2f} "
              f"engine_ttft {med('ttft_engine_ms'):.2f} client_ttft {med('client'):.2f} "
              f"prefill tok/s {med('delta') / med('prefill_ms') * 1e3:.0f}  (n={len(rows)})")


if __name__ == "__main__":
    main()
