#!/usr/bin/env python3
"""KV persistence follow-up checks (branch sup-kv-persist): exact state, controls, robustness, cost.

usage: bench/kv_exact_test.py SERVE_BIN DIR [--phase exact,control,robust,cost]

All servers run with PICKLE_DET_WARMUP=1 so process-start noise is out of the comparisons.
 exact   spec none: warm server W asks turn 1, turn 2, turn 2 again (logits dumped), stops (saves);
         restored server R asks turn 2 (logits dumped). Compares save/load checksums, the
         device round-trip verify line, and the FP32 logits of the first token (W's repeat vs R).
 control spec auto, N follow-up questions on one 98K document, 128 greedy tokens each:
         C1, C2 = fresh servers asking each question directly (cold prefill); W = turn 1 then the
         questions (warm); R = restored from W, turn 1 then the questions. Reports per pair how
         many answers differ and where they first diverge.
 robust  rejection on other --ctx, other --kv, other model dir (symlink farm with one json byte
         changed), RAM tier on; SIGKILL during a save; disk full (RLIMIT_FSIZE) on save.
 cost    start with the switch on and no file vs off; stop with a 150K conversation on vs off.
"""
import argparse, json, os, re, resource, shutil, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kv_persist_test as kt  # noqa: E402
import dry_replay as dr  # noqa: E402

B = os.path.expanduser("~/Work/basalt-test")
MODEL = f"{B}/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"
DFLASH = f"{B}/ckpt/Qwen4-35B-A3B-Dflash2"
PORT = dr.PORT
QUESTIONS = ["Name three file names that appear in the document.",
             "Which programming language is used? Answer with evidence.",
             "List five function names you see.",
             "What does the conversation cache do, according to the document?",
             "Summarise the document in three bullet points.",
             "Which CUDA kernels are mentioned?"]


def start(a, env, tag, ctx=262144, kv="k8v8", spec="none", model=MODEL, limit_fsize=None):
    log = os.path.join(a.dir, f"{tag}.log")
    cmd = [a.serve, "--model-dir", model, "--dflash-dir", DFLASH, "--ctx", str(ctx), "--prefill-chunk", "4096",
           "--kv", kv, "--spec", spec, "--host", "127.0.0.1", "--port", str(PORT)]
    e = dict(os.environ, PICKLE_LOOP_GUARD="0", PICKLE_DET_WARMUP="1",
             PATH=f"{B}/venv/bin:/opt/cuda/bin:" + os.environ["PATH"])
    e.update(env)

    def pre():
        os.setsid()
        if limit_fsize:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit_fsize, resource.RLIM_INFINITY))
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=e, preexec_fn=pre)
    for _ in range(1200):
        if p.poll() is not None:
            raise SystemExit(f"server exited, see {log}")
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3))["data"]:
                return p, log, time.time() - t0
        except Exception:
            pass
        time.sleep(0.25)
    os.killpg(p.pid, signal.SIGKILL)
    raise SystemExit("server did not load")


def stop(p, timeout=60):
    t = time.time()
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        return None
    return time.time() - t


def ask(messages, max_tokens=48):
    r = dr.post({"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                 "enable_thinking": False}, timeout=900)
    return r["choices"][0]["message"].get("content") or ""


def grep(log, pat):
    return re.findall(pat, open(log).read())


def persist_env(a, extra=None):
    e = {"PICKLE_KV_PERSIST": "1", "PICKLE_KV_PERSIST_PATH": a.file}
    e.update(extra or {})
    return e


def first_div(x, y):
    for i, (c, d) in enumerate(zip(x, y)):
        if c != d:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def m1_of(size=100000, salt="A"):
    return [{"role": "user", "content": kt.doc(int(size * 3.4), salt) + "\n\nIn one sentence: what is this document about?"}]


def phase_exact(a, out):
    if os.path.exists(a.file):
        os.remove(a.file)
    dump = os.path.join(a.dir, "logits")
    for f in os.listdir(a.dir):
        if f.startswith("logits."):
            os.remove(os.path.join(a.dir, f))
    m1 = m1_of()
    p, log, _ = start(a, persist_env(a, {"PICKLE_LOGIT_DUMP": dump + "W"}), "exact-W")
    a1 = ask(m1)
    m2 = m1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": QUESTIONS[0]}]
    a2 = ask(m2)
    a2b = ask(m2)
    stop(p)
    saved = grep(log, r"saved a conversation of (\d+) tokens.*checksum ([0-9a-f]+)")
    p, log2, _ = start(a, persist_env(a, {"PICKLE_LOGIT_DUMP": dump + "R", "PICKLE_KV_PERSIST_VERIFY": "1"}),
                       "exact-R")
    loaded = grep(log2, r"loaded a conversation of (\d+) tokens.*checksum ([0-9a-f]+)")
    verify = grep(log2, r"kv persist verify: (.*)")
    a2r = ask(m2)
    stop(p)
    def dumps(tag):
        fs = sorted((f for f in os.listdir(a.dir) if f.startswith(f"logits{tag}.")), key=lambda f: int(f.split(".")[-1]))
        return [open(os.path.join(a.dir, f), "rb").read() for f in fs]
    w, rr = dumps("W"), dumps("R")
    lw3, lw4, lr2 = w[-2], w[-1], rr[-1]
    out["exact"] = {"saved": saved, "loaded": loaded, "checksums_equal": bool(saved and loaded and saved[-1] == loaded[-1]),
                    "verify": verify, "logits_W_turn2_repeat_eq_R": lw4 == lr2, "logits_W_turn2_eq_repeat": lw3 == lw4,
                    "text_equal": a2r == a2b, "text_W2_eq_W2b": a2 == a2b,
                    "reuse_W": grep(log, r"done prompt=(\d+) reused=(\d+)")[-1], "reuse_R": grep(log2, r"done prompt=(\d+) reused=(\d+)")[-1]}
    print(json.dumps(out["exact"]), flush=True)


def phase_control(a, out):
    n = a.questions
    m1 = m1_of()
    res = {}
    if os.path.exists(a.file):
        os.remove(a.file)
    p, log, _ = start(a, persist_env(a), "ctl-W", spec="auto")
    a1 = ask(m1)
    base = m1 + [{"role": "assistant", "content": a1}]
    res["W"] = [ask(base + [{"role": "user", "content": q}], 128) for q in QUESTIONS[:n]]
    stop(p)
    p, log, _ = start(a, persist_env(a), "ctl-R", spec="auto")
    ra1 = ask(m1)
    res["R"] = [ask(base + [{"role": "user", "content": q}], 128) for q in QUESTIONS[:n]]
    res["R_turn1_equal"] = ra1 == a1
    stop(p)
    for c in ("C1", "C2"):
        p, log, _ = start(a, {}, f"ctl-{c}", spec="auto")
        res[c] = [ask(base + [{"role": "user", "content": q}], 128) for q in QUESTIONS[:n]]
        stop(p)
    pairs = {}
    for x, y in (("C1", "C2"), ("W", "C1"), ("W", "C2"), ("R", "W"), ("R", "C1")):
        divs = [first_div(u, v) for u, v in zip(res[x], res[y])]
        pairs[f"{x}-{y}"] = {"differ": sum(d is not None for d in divs), "of": n, "first_div_chars": divs}
    out["control"] = {"pairs": pairs, "R_turn1_equal": res["R_turn1_equal"]}
    json.dump(res, open(os.path.join(a.dir, "control-answers.json"), "w"), indent=1)
    print(json.dumps(out["control"]), flush=True)


def phase_robust(a, out):
    r = {}
    m1 = m1_of()
    # A valid file to start from.
    if os.path.exists(a.file):
        os.remove(a.file)
    p, log, _ = start(a, persist_env(a), "rob-make")
    ask(m1)
    stop(p)
    good = a.file + ".good"
    shutil.copy2(a.file, good)
    r["mode_file"] = oct(os.stat(a.file).st_mode & 0o777)
    r["mode_dir"] = oct(os.stat(a.dir).st_mode & 0o777)

    def restore_good():
        shutil.copy2(good, a.file)
        os.chmod(a.file, 0o600)

    def rejected(tag, **kw):
        restore_good()
        p, log, _ = start(a, persist_env(a, kw.pop("env", {})), tag, **kw)
        stop(p)
        why = grep(log, r"kv persist: ignoring .*? \((.*)\); removed")
        return {"loaded": bool(grep(log, r"kv persist: loaded")), "why": why, "file_left": os.path.exists(a.file)}
    r["ctx131072"] = rejected("rob-ctx", ctx=131072)
    r["kv_k8v4"] = rejected("rob-kv", kv="k8v4")
    farm = os.path.join(a.dir, "model-farm")
    shutil.rmtree(farm, ignore_errors=True)
    os.makedirs(farm)
    for f in os.listdir(MODEL):
        if f != "config.json":
            os.symlink(os.path.join(MODEL, f), os.path.join(farm, f))
    shutil.copy2(os.path.join(MODEL, "config.json"), os.path.join(farm, "config.json"))
    with open(os.path.join(farm, "config.json"), "a") as fh:
        fh.write("\n")
    r["model_dir_changed"] = rejected("rob-model", model=farm)
    r["ram_tier"] = rejected("rob-tier", env={"PICKLE_RAM_KV": "1"})
    # Tier on, save side: a conversation exists, the save must refuse and write nothing.
    restore_good()
    os.remove(a.file)
    p, log, _ = start(a, persist_env(a, {"PICKLE_RAM_KV": "1"}), "rob-tier-save")
    ask(m1)
    stop(p)
    r["ram_tier_save"] = {"line": grep(log, r"kv persist: (RAM KV tier.*)"), "file": os.path.exists(a.file)}
    # Switch off: the file is removed at start.
    restore_good()
    p, log, _ = start(a, {"PICKLE_KV_PERSIST_PATH": a.file}, "rob-off")
    stop(p)
    r["switch_off_removes"] = not os.path.exists(a.file)
    # SIGKILL during a save: the old file must survive intact (it loads), the temp file is cleaned.
    restore_good()
    p, log, _ = start(a, persist_env(a), "rob-kill")
    ask(m1_of(150000, "B"))
    os.killpg(p.pid, signal.SIGTERM)
    tmp_seen = 0
    for _ in range(4000):
        tmps = [f for f in os.listdir(a.dir) if f.startswith(os.path.basename(a.file) + ".tmp.")]
        if tmps:
            s = os.path.getsize(os.path.join(a.dir, tmps[0]))
            if s > 300 << 20:
                tmp_seen = s
                break
        time.sleep(0.005)
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()
    left = [f for f in os.listdir(a.dir) if ".tmp." in f]
    p, log, _ = start(a, persist_env(a), "rob-kill-after")
    stop(p)
    r["sigkill"] = {"tmp_bytes_when_killed": tmp_seen, "tmp_left_after_kill": left,
                    "old_file_loaded": grep(log, r"loaded a conversation of (\d+) tokens"),
                    "tmp_cleanup": grep(log, r"removed (\d+) temp file"),
                    "tmp_left_after_restart": [f for f in os.listdir(a.dir) if ".tmp." in f]}
    # Disk full on save: RLIMIT_FSIZE 200 MiB (the log stays far below), SIGXFSZ ignored.
    restore_good()
    p, log, _ = start(a, persist_env(a), "rob-full", limit_fsize=200 << 20)
    ask(m1_of(150000, "B"))
    st = stop(p, timeout=30)
    r["disk_full"] = {"stop_seconds": st, "warn": grep(log, r"kv persist: (save to .* failed.*)"),
                      "old_file_intact": open(a.file, "rb").read() == open(good, "rb").read() if os.path.exists(a.file) else False,
                      "tmp_left": [f for f in os.listdir(a.dir) if ".tmp." in f]}
    out["robust"] = r
    print(json.dumps(r), flush=True)


def phase_cost(a, out):
    c = {}
    if os.path.exists(a.file):
        os.remove(a.file)
    for rep in range(2):
        for tag, env in (("on", persist_env(a)), ("off", {})):
            p, log, t = start(a, env, f"cost-start-{tag}{rep}")
            stop(p)
            c.setdefault(f"start_{tag}", []).append(round(t, 2))
            if tag == "on":
                c.setdefault("identity_ms", []).append(grep(log, r"identity in (\d+) ms"))
            if os.path.exists(a.file):
                os.remove(a.file)
    for tag, env in (("on", persist_env(a)), ("off", {})):
        p, log, _ = start(a, env, f"cost-stop-{tag}")
        ask(m1_of(150000, "B"))
        c[f"stop_150k_{tag}"] = round(stop(p), 2)
        c[f"stop_150k_{tag}_tokens"] = grep(log, r"done prompt=(\d+)")[-1:]
        c[f"stop_150k_{tag}_save"] = grep(log, r"(saved a conversation of \d+ tokens.*? in \d+ ms)")
    out["cost"] = c
    print(json.dumps(c), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve")
    ap.add_argument("dir")
    ap.add_argument("--phase", default="exact,control,robust,cost")
    ap.add_argument("--questions", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.dir, mode=0o700, exist_ok=True)
    os.chmod(a.dir, 0o700)
    a.file = os.path.join(a.dir, "kv.bin")
    out = {}
    for ph in a.phase.split(","):
        globals()[f"phase_{ph}"](a, out)
        json.dump(out, open(os.path.join(a.dir, f"result-{ph}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
