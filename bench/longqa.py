#!/usr/bin/env python3
"""Long-prompt fact recall past 256K: does the RAM KV tier keep facts planted early?

Builds one long prompt (~400K tokens of real filler text) with 5 numbered facts near the
start and one control fact on the last line, then runs qwengine-serve twice -- once with
PICKLE_RAM_KV=0 (all KV in VRAM) and once with PICKLE_RAM_KV=1 (hot + LRU cache in VRAM,
cold pages in pinned host RAM) -- at the same --ctx, asks for each fact in its own streaming
request (temperature 0, no thinking) and checks the answer contains the planted value.

Token counts come from the engine itself: two short probe requests measure tokens/char, so the
prompt is sized in real tokens without a tokenizer dependency.

usage: bench/longqa.py [--binary build/apps/qwengine-serve] [--ctx 524288] [--tokens 400000]
Run it on aidator (GPU): bench/on-aidator 'python3 bench/longqa.py ...'
"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.error, urllib.request

B = os.path.expanduser("~/Work/basalt-test")
MODEL = os.path.join(B, "ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe")
DFLASH = os.path.join(B, "ckpt/Qwen4-35B-A3B-Dflash2")
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

# ---------------------------------------------------------------- facts to plant
FACTS = [  # (label, sentence planted near the start, question, needles the answer must contain)
    ("fact 1", "Fact 1: the lighthouse keeper's cat is called Mimsy.",
     "What was fact 1 in the log above? Answer with just the cat's name.", ["mimsy"]),
    ("fact 2", "Fact 2: the brass key opens locker number 7381.",
     "What was fact 2 in the log above? Answer with just the locker number.", ["7381"]),
    ("fact 3", "Fact 3: the harbour bell rings exactly 41 times at dawn.",
     "What was fact 3 in the log above? Answer with just the number.", ["41"]),
    ("fact 4", "Fact 4: the keeper's daughter is named Vanora Trelawney.",
     "What was fact 4 in the log above? Answer with just the name.", ["trelawney", "vanora"]),
    ("fact 5", "Fact 5: the supply ship's radio callsign is Kestrel-November-49.",
     "What was fact 5 in the log above? Answer with just the callsign.", ["kestrel", "november"]),
]
MID_FACT = "Fact M: the spare lens crate is stored in cellar bay 5562."
MID_Q = "What was fact M in the middle of the log above? Answer with just the cellar bay number."
MID_NEEDLE = ["5562"]
TAIL_FACT = "Fact T: the final log entry number is 90210."
TAIL_Q = "What is the log entry number on the last line of the log above? Answer with just the number."
TAIL_NEEDLE = ["90210"]

HEADER = ("Below is the maintenance log of a coastal lighthouse station, transcribed in full. "
          "Read it carefully; you will be asked about details in it afterwards. "
          "The log opens with five numbered facts that must not be confused with each other.\n\n")
FOOTER = ("\n\nThat is the whole log. Answer questions about it from memory of the log above, "
          "referring to the numbered facts at the very top and to the last line at the very bottom.\n")

# real prose filler (no digits, no planted words) -- ~2.9K chars, cycled in a rotating order
PARAS = [
    "The lighthouse stands on a granite shoulder above the sound, where the swell folds itself into white "
    "and the wind carries salt far enough inland to burn the gardens. Every morning the keeper walks the "
    "length of the causeway with a lantern he does not need, because the habit outlived the reason for it, "
    "and he counts the gulls that lift off the rail as he passes. The station house behind him keeps its "
    "own weather: damp in the pantry, warm in the kitchen, and a permanent smell of tarred rope in the "
    "passage where the oilskins hang in a row.",

    "Paint is the endless labour of the place. The tower takes a coat of white in spring and a coat of red "
    "on the gallery rail before the autumn gales, and the salt eats both long before the next season comes "
    "round. The keeper works in short stretches, scraping in the morning while the metal is cold and "
    "painting in the afternoon when it has dried, and he keeps a tally of the rungs he has covered on the "
    "back of a torn chart so that the work does not swallow the whole day.",

    "Ships pass the sound in a slow procession that the keeper has learned to read by sound alone. The "
    "ferries have a flat note to their engines, the trawlers a rattle, and the big bulk carriers a low hum "
    "that arrives before the hull shows above the horizon. On clear nights he logs them by the pattern of "
    "their lights, and on thick nights he listens instead, sitting at the window of the watch room with the "
    "logbook open and the pencil moving only when a shape resolves out of the fog.",

    "The lamp itself is a patient machine. Its lens is a stack of glass prisms that turn a small flame into "
    "a blade of light sweeping the water, and the clockwork that drives it is wound by hand twice a night "
    "so that the flash never stutters. When the mechanism misbehaves the keeper strips it down on the bench "
    "in the workshop, laying the wheels out in order on a cloth, and he does not stop until the rotation is "
    "smooth again, however late the hour has become.",

    "Visitors are rare and mostly welcome. The supply boat brings the mail, the flour, the paraffin and "
    "whatever the keeper has ordered by radio, and the pilot who runs it stays for coffee and news of the "
    "mainland before the tide turns. In summer a few walkers come out along the causeway to look at the "
    "tower, and the keeper answers their questions about the light, the foghorn and the storms, then sees "
    "them back to the gate before the water covers the stones again.",
]


# ---------------------------------------------------------------- non-repetitive filler (--filler src)
# Real, varied text: this repo's own C++/CUDA sources (src/, no private data), split into blank-line
# separated chunks and shuffled with a fixed seed, so no paragraph repeats until the corpus (~1.9M
# chars, ~500K tokens) is used up. Facts are planted at fixed depths of the filler.
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
DEPTH_FACTS = [  # (label, sentence, question, needles, depth fraction of the filler)
    ("d10", "Fact A: the lighthouse keeper's cat is called Mimsy.",
     "What is the cat's name in fact A, planted somewhere in the text above? Answer with just the name.",
     ["mimsy"], 0.10),
    ("d25", "Fact B: the keeper's daughter is named Vanora Trelawney.",
     "What is the daughter's name in fact B, planted somewhere in the text above? Answer with just the name.",
     ["trelawney", "vanora"], 0.25),
    ("d50", "Fact C: the spare lens crate is stored in cellar bay 5562.",
     "Which cellar bay holds the spare lens crate in fact C, planted somewhere in the text above? "
     "Answer with just the number.", ["5562"], 0.50),
    ("d75", "Fact D: the supply ship's radio callsign is Kestrel-November-49.",
     "What is the supply ship's radio callsign in fact D, planted somewhere in the text above? "
     "Answer with just the callsign.", ["kestrel", "november"], 0.75),
]
SRC_TAIL_FACT = "Fact T: the final entry number is 90210."
SRC_TAIL_Q = "What is the final entry number on the last line of the text above? Answer with just the number."
SRC_HEADER = ("Below is a long, shuffled collection of source-code excerpts from a GPU inference engine. "
              "Four short plain-English facts (Fact A to Fact D) are hidden at different places in it; "
              "you will be asked about them afterwards.\n\n")
SRC_FOOTER = ("\n\nThat is the whole text. Answer the question from memory of the text above.\n")
_SRC_CHUNKS = None


def src_chunks():
    global _SRC_CHUNKS
    if _SRC_CHUNKS is None:
        import random
        chunks = []
        for root, _dirs, files in sorted(os.walk(SRC_DIR)):
            for f in sorted(files):
                if f.endswith((".cpp", ".h", ".cu", ".cuh")):
                    text = open(os.path.join(root, f), errors="replace").read()
                    chunks += [c.strip("\n") for c in text.split("\n\n") if c.strip()]
        random.Random(1234).shuffle(chunks)
        _SRC_CHUNKS = chunks
    return _SRC_CHUNKS


def src_filler_for(chars):
    out, n = [], 0
    chunks = src_chunks()
    i = 0
    while n < chars:
        c = chunks[i % len(chunks)]
        out.append(c); n += len(c) + 2; i += 1
    return "\n\n".join(out)[:chars]


def build_prompt_src(filler_chars):
    """Facts A-D at 10/25/50/75 % of the shuffled source filler (between chunks), fact T last."""
    filler = src_filler_for(filler_chars)
    parts, last = [], 0
    for _label, sentence, _q, _n, depth in DEPTH_FACTS:
        cut = filler.find("\n\n", int(len(filler) * depth))
        cut = cut if cut > 0 else int(len(filler) * depth)
        parts.append(filler[last:cut] + "\n\n" + sentence)
        last = cut
    parts.append(filler[last:])
    return SRC_HEADER + "".join(parts) + "\n\n" + SRC_TAIL_FACT + SRC_FOOTER


# ---------------------------------------------------------------- prompts
def filler_for(chars):
    """~chars of real prose, paragraphs rotated per block so the repetition is not exact."""
    out, i, n = [], 0, len(PARAS)
    while sum(len(p) for p in out) < chars:
        block = [PARAS[(i + j) % n] for j in range(n)]
        out.append("\n\n".join(block))
        i = (i + 1) % n
    return "\n\n".join(out)[:chars]


def build_prompt(filler_chars):
    """Facts 1-5 at the top, fact M at ~50% depth (between paragraphs), fact T on the last line."""
    facts = "\n".join(f[1] for f in FACTS)
    filler = filler_for(filler_chars)
    cut = filler.find("\n\n", len(filler) // 2)
    cut = cut if cut > 0 else len(filler) // 2
    filler = filler[:cut] + "\n\n" + MID_FACT + filler[cut:]
    return HEADER + facts + "\n\n" + filler + "\n\n" + TAIL_FACT + FOOTER


# ---------------------------------------------------------------- http
def post(port, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def ask_plain(port, prompt, mt=8, timeout=300):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": 0, "enable_thinking": False}
    d = json.load(post(port, body, timeout))
    usage = d.get("usage") or {}
    tim = d.get("timings") or {}
    return d["choices"][0]["message"]["content"] or "", int(usage.get("prompt_tokens") or tim.get("prompt_n") or 0)


def ask_stream(port, prompt, mt=32, timeout=900):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": 0, "enable_thinking": False, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.time(); first = None; text = []; usage = {}; timings = {}
    for raw in post(port, body, timeout):
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        if isinstance(d.get("timings"), dict):
            timings = d["timings"]
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece:
                if first is None:
                    first = time.time()
                text.append(piece)
    t1 = time.time()
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    dec_s = float(timings.get("predicted_ms") or 0) / 1000.0
    decode_tps = (pred_n / dec_s) if dec_s > 0 else ((pred_n - 1) / (t1 - first) if first and pred_n > 1 else 0.0)
    return {"text": "".join(text).strip(),
            "ttft": (first or t1) - t0,
            "prompt_tokens": int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
            "cache_n": int(timings.get("cache_n") or 0),
            "completion_tokens": pred_n,
            "decode_tps": decode_tps}


# ---------------------------------------------------------------- server
def wait_ready(port, proc, log_path, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if proc.poll() is not None:
            return f"exited with code {proc.returncode}"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return None
        except Exception:
            pass
        time.sleep(2)
    return "timed out waiting for /v1/models"


def start_server(a, tier_on, ctx, log_path):
    cmd = [a.binary, "--model-dir", a.model_dir, "--ctx", str(ctx),
           "--prefill-chunk", str(a.prefill_chunk), "--kv", a.kv, "--spec", a.spec,
           "--host", "127.0.0.1", "--port", str(a.port)]
    if a.dflash_dir and os.path.isdir(a.dflash_dir):
        cmd += ["--dflash-dir", a.dflash_dir]
    env = dict(os.environ)
    env["PICKLE_RAM_KV"] = "1" if tier_on else "0"
    if tier_on:
        env.setdefault("PICKLE_RAM_KV_HOT_TOKENS", "131072")
        env.setdefault("PICKLE_RAM_KV_CACHE_TOKENS", "131072")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    return proc, log


def stop_server(proc, log):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
    log.flush(); log.close()


def oom_lines(log_path):
    try:
        lines = open(log_path, errors="replace").read().splitlines()
    except OSError:
        return []
    pat = re.compile(r"out of memory|cudaMalloc|not enough GPU memory|OOM", re.I)
    return [l for l in lines if pat.search(l)][:4]


def tail(log_path, n=6):
    try:
        return open(log_path, errors="replace").read().splitlines()[-n:]
    except OSError:
        return []


# ---------------------------------------------------------------- measurements
def norm(s):
    return re.sub(r"[\s_\-]+", " ", s.lower())


def hit(answer, needles):
    a = norm(answer)
    return any(re.search(r"(?<![0-9a-z])" + re.escape(norm(n)) + r"(?![0-9a-z])", a) for n in needles)


def measure_ratio(a):
    """tokens/char from two probes of the same text at different sizes (server's own count)."""
    res = []
    for chars in (4000, 48000):
        p = (SRC_HEADER + src_filler_for(chars) + SRC_FOOTER) if a.filler == "src" else \
            (HEADER + filler_for(chars) + FOOTER)
        _, n = ask_plain(a.port, p, mt=2)
        res.append((len(p), n))
    (c1, n1), (c2, n2) = res
    slope = (n2 - n1) / max(1, (c2 - c1))
    return max(slope, 0.05), res


def run_tier(a, tier_on, ctx, prompt, target):
    log_path = os.path.join(OUTDIR, f"longqa-{'on' if tier_on else 'off'}-ctx{ctx}.log")
    rec = {"tier": "ON" if tier_on else "OFF", "ctx": ctx, "facts": [], "error": None}
    proc, log = start_server(a, tier_on, ctx, log_path)
    try:
        err = wait_ready(a.port, proc, log_path, a.startup_timeout)
        if err:
            rec["error"] = f"server not ready: {err}"
            rec["oom"] = oom_lines(log_path)
            rec["log_tail"] = tail(log_path, 12)
            return rec, prompt
        if prompt is None:  # first tier up: size the prompt in real tokens from this server
            ratio, probes = measure_ratio(a)
            filler_chars = max(4000, int(round((target - 260) / ratio)))
            prompt = build_prompt_src(filler_chars) if a.filler == "src" else build_prompt(filler_chars)
            rec["ratio"] = ratio
            rec["probes"] = probes
            rec["chars"] = len(prompt)
            print(f"  probes {probes} -> {ratio:.4f} tok/char; prompt {len(prompt)} chars "
                  f"(~{int(len(prompt) * ratio)} tokens), "
                  + ("facts A-D at 10/25/50/75 % depth" if a.filler == "src" else "5 facts in the first ~200 tokens")
                  + ", control fact on the last line", flush=True)
        if a.filler == "src":
            rows = [f[:4] for f in DEPTH_FACTS] + [("tail", SRC_TAIL_FACT, SRC_TAIL_Q, TAIL_NEEDLE)]
        else:
            rows = FACTS + [("mid", MID_FACT, MID_Q, MID_NEEDLE), ("tail", TAIL_FACT, TAIL_Q, TAIL_NEEDLE)]
        for label, _sentence, question, needles in rows:
            q = prompt + "\n\n" + question
            try:
                r = ask_stream(a.port, q, mt=a.max_tokens, timeout=a.request_timeout)
            except Exception as e:
                rec["facts"].append({"label": label, "hit": None, "answer": f"REQUEST FAILED: {e}"})
                if label == "tail":
                    break
                continue
            rec["facts"].append({"label": label, "hit": hit(r["text"], needles), "answer": r["text"][:120],
                                 "ttft": r["ttft"], "decode_tps": r["decode_tps"],
                                 "prompt_tokens": r["prompt_tokens"], "cache_n": r["cache_n"],
                                 "completion_tokens": r["completion_tokens"]})
        got = [f for f in rec["facts"] if f["hit"] is not None]
        rec["prompt_tokens"] = max([f["prompt_tokens"] for f in rec["facts"] if f.get("prompt_tokens")] or [0])
        rec["early_hits"] = sum(1 for f in got if f["hit"] and f["label"].startswith(("fact", "d")))
        rec["mid_hit"] = next((f["hit"] for f in got if f["label"] == "mid"), None)
        rec["tail_hit"] = next((f["hit"] for f in got if f["label"] == "tail"), None)
        ttfts = [f["ttft"] for f in got if f.get("ttft") is not None]
        tps = [f["decode_tps"] for f in got if f.get("decode_tps")]
        rec["ttft"] = ttfts[0] if ttfts else None                  # first (cold) request
        rec["ttft_warm"] = (sum(ttfts[1:]) / len(ttfts[1:])) if len(ttfts) > 1 else None
        rec["decode_tps"] = (sum(tps) / len(tps)) if tps else None
        rec["log_path"] = log_path
        # cold prefill rate of the first fact request, from the server's own "request N done" line
        try:
            pat = re.compile(r"done prompt=(\d+) reused=(\d+) .* prefill=([0-9.]+)s")
            rows_ = [m.groups() for m in map(pat.search, open(log_path, errors="replace")) if m]
            big = [r_ for r_ in rows_ if int(r_[0]) >= rec["prompt_tokens"] - 64 and int(r_[1]) == 0]
            if big:
                rec["prefill_tps"] = int(big[0][0]) / max(1e-9, float(big[0][2]))
                rec["prefill_s"] = float(big[0][2])
        except OSError:
            pass
        return rec, prompt
    finally:
        stop_server(proc, log)
        time.sleep(3)


def probe_starts(a, ctx):
    """Can the all-VRAM (tier OFF) build even start at this ctx? Also confirms tier ON starts."""
    out = {}
    for tier_on in (False, True):
        log_path = os.path.join(OUTDIR, f"longqa-probe-{'on' if tier_on else 'off'}-ctx{ctx}.log")
        proc, log = start_server(a, tier_on, ctx, log_path)
        try:
            err = wait_ready(a.port, proc, log_path, a.startup_timeout)
        finally:
            stop_server(proc, log)
            time.sleep(3)
        out[tier_on] = {"ok": err is None, "error": err, "oom": oom_lines(log_path), "log": log_path}
        print(f"  probe ctx {ctx} tier {'ON ' if tier_on else 'OFF'}: "
              f"{'ready' if err is None else 'FAILED (' + str(err) + ')'}"
              + (f" oom={out[tier_on]['oom'][:1]}" if out[tier_on]["oom"] else ""), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "..", "build", "apps", "qwengine-serve"))
    ap.add_argument("--model-dir", default=MODEL)
    ap.add_argument("--dflash-dir", default=DFLASH)
    ap.add_argument("--ctx", type=int, default=int(os.environ.get("PICKLE_CTX", "524288")))
    ap.add_argument("--fallback-ctx", type=int, default=int(os.environ.get("PICKLE_FALLBACK_CTX", "327680")))
    ap.add_argument("--tokens", type=int, default=int(os.environ.get("PICKLE_LONGQA_TOKENS", "400000")))
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--kv", default="k8v8")
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--spec", default="auto")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--request-timeout", type=int, default=900)
    ap.add_argument("--startup-timeout", type=int, default=1200)
    ap.add_argument("--tiers", default="on,off", help="which runs, in order: on,off | on | off")
    ap.add_argument("--skip-probe", action="store_true", help="assume both tiers start at --ctx")
    ap.add_argument("--filler", choices=["prose", "src"], default="prose",
                    help="prose: rotated lighthouse paragraphs, facts at the top (easy); src: shuffled "
                         "repo sources (non-repetitive), facts at 10/25/50/75 %% depth (harder)")
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    a.binary = os.path.abspath(a.binary)
    if not os.access(a.binary, os.X_OK):
        sys.exit(f"no executable at {a.binary} (build first)")

    print(f"engine {a.binary}\nctx {a.ctx}  target {a.tokens} tokens  kv {a.kv}", flush=True)

    probe = {}
    ctx = a.ctx
    if not a.skip_probe:
        print("probe: can each tier start at this ctx?", flush=True)
        probe = probe_starts(a, ctx)
        if not probe[True]["ok"]:
            sys.exit("tier ON cannot start either; see the probe log")
        if not probe[False]["ok"]:
            oom = probe[False]["oom"][:2]
            print(f"tier OFF OOMs at ctx {ctx} {oom}; falling back to ctx {a.fallback_ctx}", flush=True)
            ctx = a.fallback_ctx
            probe = probe_starts(a, ctx)
            if not probe[False]["ok"]:
                sys.exit(f"tier OFF cannot start at {ctx} either: {probe[False]['error']}")

    target = min(a.tokens, ctx - 8192)
    print(f"\nbuilding ~{target} tokens of prompt at ctx {ctx} (sized in real tokens by the engine)", flush=True)

    nf = len(DEPTH_FACTS) if a.filler == "src" else len(FACTS)
    results = []
    prompt = None
    for tier_on in [t.strip() == "on" for t in a.tiers.split(",") if t.strip()]:
        print(f"\n=== tier {'ON ' if tier_on else 'OFF'} (PICKLE_RAM_KV={1 if tier_on else 0}) ctx {ctx} ===",
              flush=True)
        r, prompt = run_tier(a, tier_on, ctx, prompt, target)
        results.append(r)
        if r.get("error"):
            print(f"  {r['error']}", flush=True)
            for l in r.get("log_tail", []):
                print("  | " + l, flush=True)
            continue
        for f in r["facts"]:
            mark = "HIT " if f["hit"] else ("miss" if f["hit"] is not None else "fail")
            print(f"  {f['label']:7s} {mark}  {f['answer']!r}", flush=True)
        print(f"  prompt_n {r['prompt_tokens']}  early {r['early_hits']}/{nf}  mid {r['mid_hit']}  tail {r['tail_hit']}  "
              f"prefill {(r.get('prefill_tps') or 0):.0f} tok/s  "
              f"ttft {(r['ttft'] or 0):.2f}s (warm {(r['ttft_warm'] or 0):.2f}s)  "
              f"decode {(r['decode_tps'] or 0):.1f} tok/s",
              flush=True)

    # ------------------------------------------------------------ table + json
    labels = [f[0] for f in (DEPTH_FACTS if a.filler == "src" else FACTS)]
    print("\n| tier | ctx | prompt_tok | " + " | ".join(labels) + " | mid | tail | hits | prefill tok/s | ttft s | warm ttft s | decode tok/s |")
    print("|---|---|---|" + "---|" * len(labels) + "---|---|---|---|---|---|---|")
    for r in results:
        if r.get("error"):
            print(f"| {r['tier']} | {r['ctx']} | - | OOM/FAILED: {r['error']} | | | | | | | | | |")
            continue
        by = {f["label"]: f for f in r["facts"]}
        cells = []
        for label in labels:
            f = by.get(label, {})
            cells.append("hit" if f.get("hit") else ("miss" if f.get("hit") is not None else "fail"))
        tail_cell = "hit" if r["tail_hit"] else ("miss" if r["tail_hit"] is not None else "fail")
        mid_cell = "hit" if r.get("mid_hit") else ("miss" if r.get("mid_hit") is not None else "fail")
        pre = f"{r['prefill_tps']:.0f}" if r.get("prefill_tps") else "-"
        ttft = f"{r['ttft']:.2f}" if r.get("ttft") else "-"
        warm = f"{r['ttft_warm']:.2f}" if r.get("ttft_warm") else "-"
        dec = f"{r['decode_tps']:.1f}" if r.get("decode_tps") else "-"
        print(f"| {r['tier']} | {r['ctx']} | {r['prompt_tokens']} | " + " | ".join(cells)
              + f" | {mid_cell} | {tail_cell} | {r['early_hits']}/{nf} | {pre} | {ttft} | {warm} | {dec} |")

    tag = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(OUTDIR, f"longqa-{tag}.json")
    json.dump({"ctx": ctx, "target_tokens": target, "chars": len(prompt or ""),
               "probe": {str(k): v for k, v in probe.items()}, "results": results},
              open(out, "w"), indent=1)
    print(f"\njson: {out}")

    on = next((r for r in results if r["tier"] == "ON"), {})
    off = next((r for r in results if r["tier"] == "OFF"), {})
    if on.get("early_hits") is not None:
        verdict = "verdict: "
        verdict += f"tier ON {on['early_hits']}/{nf} early facts" + (f" and tail {on['tail_hit']}" if on.get("tail_hit") is not None else "")
        if off.get("error"):
            verdict += f"; tier OFF could not run ({off['error']})"
        elif off.get("early_hits") is not None:
            verdict += f" vs tier OFF {off['early_hits']}/{nf} early facts"
            verdict += " -- SAME recall, the RAM tier loses nothing" if off["early_hits"] == on["early_hits"] else " -- DIFFERENT recall, investigate"
        print(verdict)


if __name__ == "__main__":
    main()
