#!/usr/bin/env python3
"""GPU-free self-test of bench/ab-real.py:  python3 bench/test_ab_real.py

Writes a fake qwengine-serve (stdlib http.server, OpenAI-compatible SSE with the fields bench.py's
real_stream_speed reads: choices[0].delta.reasoning_content/content, usage.completion_tokens,
usage.completion_tokens_details.reasoning_tokens, timings.draft_n/draft_n_accepted) that accepts the
bench's server flags, and checks:
  1. A/A: the CI spans 0 (NO DIFFERENCE), same token path on ~all pairs.
  2. B 5% faster with per-request noise and per-seed "path" speed spread: the CI finds it (WIN),
     and the estimate is close to +5%.
  3. B with a different token path per pair (FAKE_PATH_SALT): the primary statistic switches to the
     tokens-weighted ratio and the harness says the paths differ.
  4. ABBA order, one server at a time (the fake refuses to start while another fake is alive),
     no server left alive after a normal exit or after SIGTERM to the harness mid-run.
  5. Unit checks of run_order / bootstrap / verdict.
  6. Clustered noise (a path flip moves a whole server run, ~3 %): simulated A/A with per-run offsets
     gives WIN/LOSS in at most ~5 % of trials (cluster bootstrap), a real +5 % is still found,
     flipped runs are counted per side; end to end with a fake that flips per process.
  7. Started under a parent `flock` on its own lock file: runs under it, does not hang.
"""
import glob, importlib.util, json, math, os, random, signal, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
AB = os.path.join(HERE, "ab-real.py")

FAKE = r'''#!/usr/bin/env python3
import hashlib, json, math, os, random, sys, time, fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
for need in ("--model-dir", "--dflash-dir", "--ctx", "--kv", "--spec"):
    assert need in args, need
piddir = os.environ["FAKE_PIDDIR"]
# one server at a time: hold an exclusive lock for the process lifetime, fail if another fake holds it
lk = open(os.path.join(piddir, "alive.lock"), "w")
try:
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    open(os.path.join(piddir, "OVERLAP"), "w").write(str(os.getpid())); sys.exit(3)
open(os.path.join(piddir, f"{os.getpid()}.pid"), "w").write(os.environ.get("FAKE_NAME", "?"))
with open(os.path.join(piddir, "order.txt"), "a") as f:
    f.write(os.environ.get("FAKE_NAME", "?") + "\n")
speed = float(os.environ.get("FAKE_SPEED", "20000"))     # tok/s
noise = float(os.environ.get("FAKE_NOISE", "0.03"))      # per-request random noise (sd of log)
pathsd = float(os.environ.get("FAKE_PATH_SD", "0.08"))   # per-(prompt,seed) path speed spread
salt = os.environ.get("FAKE_PATH_SALT", "")
# a per-SERVER path flip, as on the real engine: with prob FAKE_FLIP_P this process samples its own paths
# (all requests) and runs FAKE_FLIP_GAIN faster
if random.Random().random() < float(os.environ.get("FAKE_FLIP_P", "0")):
    salt += f"flip{os.getpid()}"; speed *= float(os.environ.get("FAKE_FLIP_GAIN", "1.03"))
ntok = int(os.environ.get("FAKE_TOKENS", "120"))
time.sleep(float(os.environ.get("FAKE_LOAD_S", "0.3")))
rng = random.Random()

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        b = json.dumps({"data": [{"id": "qwen4-35b-a3b"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["stream"] and body["enable_thinking"] and body["temperature"] > 0
        seed = body["seed"]; prompt = body["messages"][0]["content"]
        key = hashlib.sha1(f"{salt}|{prompt}|{seed}".encode()).digest()
        pr = random.Random(key)                       # the "token path": a function of (prompt, seed)
        n = min(body["max_tokens"], int(ntok * (0.6 + 0.8 * pr.random())))
        v = speed * math.exp(pathsd * pr.gauss(0, 1)) * math.exp(noise * rng.gauss(0, 1))
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close"); self.end_headers()
        def ev(d):
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
        words = [f"w{pr.randrange(1000)}" for _ in range(8)]
        ev({"choices": [{"delta": {"reasoning_content": words[0]}}]})
        t_first = time.time()
        for w in words[1:]:
            ev({"choices": [{"delta": {"reasoning_content": " " + w}}]})
        ev({"choices": [{"delta": {"content": "done"}}]})
        dn = 3 * n // 2; da = n // 2
        ev({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"draft_n": dn, "draft_n_accepted": da}})
        rest = (n - 1) / v - (time.time() - t_first)
        if rest > 0: time.sleep(rest)
        ev({"choices": [], "usage": {"completion_tokens": n, "prompt_tokens": 50,
                                     "completion_tokens_details": {"reasoning_tokens": n // 2}}})
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        self.close_connection = True

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:   # a zombie counts as dead
        return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
    except FileNotFoundError:
        return False


def run_ab(tmp, name, extra, port, env_a=(), env_b=(), rounds=4, seeds=24):
    piddir = os.path.join(tmp, name); os.makedirs(piddir)
    fake = os.path.join(tmp, "fake-serve")
    cmd = [sys.executable, AB, "--a", fake, "--b", fake, "--rounds", str(rounds), "--seeds", str(seeds),
           "--tag", name, "--port", str(port), "--no-lock", "--allow-live", "--no-gpu-tools", "--out-dir", tmp,
           "--settle", "0", "--request-timeout", "20", "--start-timeout", "20", "--bootstrap", "4000",
           "--env-a", "FAKE_NAME=A", "--env-b", "FAKE_NAME=B"]
    for e in env_a: cmd += ["--env-a", e]
    for e in env_b: cmd += ["--env-b", e]
    cmd += extra
    env = dict(os.environ, FAKE_PIDDIR=piddir)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    print(f"--- {name} ({time.time() - t0:.1f}s, rc {p.returncode})")
    print("\n".join("    " + l for l in p.stdout.strip().splitlines()[-12:]))
    if p.returncode != 0:
        print(p.stderr[-3000:])
    res = json.load(open(os.path.join(tmp, f"ab-{name}.json")))
    return p, res, piddir


def no_survivors(piddir):
    pids = [int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(piddir, "*.pid"))]
    return pids and not any(alive(pid) for pid in pids) and not os.path.exists(os.path.join(piddir, "OVERLAP"))


def main():
    spec = importlib.util.spec_from_file_location("ab_real", AB)
    ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
    print("unit checks")
    check(ab.run_order(4) == list("ABBAABBA"), "run_order(4) = A B B A A B B A")
    check(ab.run_order(1) == ["A", "B"], "run_order(1) = A B")
    pts = [{"prompt": "x", "ratio": r, "a_tok": 100, "b_tok": 100, "a_sec": 1, "b_sec": 1 / r}
           for r in (1.04, 1.05, 1.06, 1.05, 1.055, 1.045)]
    pt, lo, hi = ab.bootstrap(pts, ab.stat_geomean, 2000)
    check(1.04 < lo < pt < hi < 1.06, f"bootstrap CI brackets the geomean ({lo:.4f} < {pt:.4f} < {hi:.4f})")
    check(ab.verdict(1.05, 1.02, 1.08)[1] == "WIN" and ab.verdict(0.95, 0.9, 0.98)[1] == "LOSS"
          and ab.verdict(1.0, 0.99, 1.01)[1] == "INCONCLUSIVE", "verdict WIN / LOSS / INCONCLUSIVE")
    check("B vs A: +5.0% [+2.0, +8.0] -> WIN" == ab.verdict(1.05, 1.02, 1.08)[0], "verdict line format")
    check(ab.verdict(1.0005, 1.0001, 1.0011, ab.min_effect_pct(0.13, 24))[1] == "INCONCLUSIVE",
          "verdict floor: the sup-fast-path A/A (+0.05% [+0.01, +0.11], sd 0.13%, 24 pairs) is INCONCLUSIVE")
    check(ab.verdict(0.998, 0.996, 0.9995, 0.3)[1] == "INCONCLUSIVE", "verdict floor applies to LOSS too")
    check(ab.verdict(1.005, 1.003, 1.007, 0.3)[1] == "WIN", "a +0.5% effect above the 0.3% floor stays a WIN")
    check(abs(ab.min_effect_pct(0.13, 24) - 0.3) < 1e-12, "floor = 0.3% when 3 sd/sqrt(n) is smaller")
    check(abs(ab.min_effect_pct(6.0, 36) - 3.0) < 1e-9, "floor = 3 sd/sqrt(n) when that is larger (6%, 36 pairs -> 3%)")
    check(ab.bench.warmup_seed_fixed(ab.bench.server_env()) is True, "bench servers fix the warmup seed by default")
    check(ab.bench.warmup_seed_fixed(ab.bench.server_env({"PICKLE_DET_WARMUP": "0"})) is False,
          "PICKLE_DET_WARMUP=0 overrides it")

    tmp = tempfile.mkdtemp(prefix="ab-real-test-")
    fake = os.path.join(tmp, "fake-serve")
    open(fake, "w").write(FAKE); os.chmod(fake, 0o755)
    base_port = 18600 + os.getpid() % 300

    print("\n1. A/A (same binary, same env): CI must span 0")
    p, res, piddir = run_ab(tmp, "aa", [], base_port)
    s = res.get("summary", {})
    check(p.returncode == 0, "exit 0")
    check(s.get("verdict") == "INCONCLUSIVE", f"A/A verdict INCONCLUSIVE ({s.get('verdict_line')})")
    check(s.get("same_path_frac", 0) == 1.0, "A/A same token path on every pair")
    check(s.get("primary") == "geomean_pair_ratio", "primary = geomean pair ratio")
    check(res["meta"]["order"] == list("ABBAABBA"), "meta order ABBA")
    order = open(os.path.join(piddir, "order.txt")).read().split()
    check(order == list("ABBAABBA"), f"servers actually started in ABBA order ({''.join(order)})")
    check(no_survivors(piddir), "never two servers at once, none alive after exit")
    check(s.get("pairs") == 3 * 24, f"pairs = 3 prompts x 24 seeds ({s.get('pairs')})")

    print("\n2. B 5% faster, noisy: CI must find it")
    p, res, piddir = run_ab(tmp, "ab5", [], base_port + 1, env_b=["FAKE_SPEED=21000"])
    s = res.get("summary", {})
    g = s.get("geomean_pair_ratio", {})
    check(s.get("verdict") == "WIN", f"verdict WIN ({s.get('verdict_line')})")
    check(abs(g.get("point", 0) - 1.05) < 0.02, f"estimate within 2 points of +5% ({100 * (g.get('point', 1) - 1):+.2f}%)")
    check(g.get("ci", [0, 0])[0] <= 1.05 <= g.get("ci", [0, 0])[1] or abs(g.get("point", 0) - 1.05) < 0.01,
          "true +5% inside the CI (or estimate within 1 point)")
    check(no_survivors(piddir), "no server alive after exit")

    print("\n3. B samples different token paths (lever changes numerics): tokens-weighted primary")
    p, res, piddir = run_ab(tmp, "abpath", [], base_port + 2, env_b=["FAKE_SPEED=21000", "FAKE_PATH_SALT=x"])
    s = res.get("summary", {})
    check(s.get("same_path_frac", 1) < 0.1, f"paths differ on most pairs ({s.get('same_path_frac')})")
    check(s.get("primary") == "tokens_weighted_ratio", "primary = tokens-weighted ratio")
    check("DIFFERENT token paths" in p.stdout, "report says the paths differ")
    check(no_survivors(piddir), "no server alive after exit")

    print("\n4. SIGTERM to the harness mid-run: its server must die")
    piddir = os.path.join(tmp, "sig"); os.makedirs(piddir)
    cmd = [sys.executable, AB, "--a", fake, "--b", fake, "--rounds", "50", "--seeds", "50", "--tag", "sig",
           "--port", str(base_port + 3), "--no-lock", "--allow-live", "--no-gpu-tools", "--out-dir", tmp, "--settle", "0"]
    h = subprocess.Popen(cmd, env=dict(os.environ, FAKE_PIDDIR=piddir, FAKE_TOKENS="400"),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while not glob.glob(os.path.join(piddir, "*.pid")) and time.time() - t0 < 20:
        time.sleep(0.1)
    time.sleep(1.0)
    pids = [int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(piddir, "*.pid"))]
    check(bool(pids) and any(alive(x) for x in pids), f"a fake server was running ({pids})")
    h.send_signal(signal.SIGTERM)
    rc = h.wait(timeout=60)
    time.sleep(0.5)
    check(rc != 0, f"harness exited non-zero on SIGTERM (rc {rc})")
    check(not any(alive(x) for x in pids), "server killed on SIGTERM")
    check(os.path.exists(os.path.join(tmp, "ab-sig.json")), "partial result written")

    print("\n5. server that never loads: start timeout + cleanup")
    hang = os.path.join(tmp, "hang-serve")
    open(hang, "w").write("#!/usr/bin/env python3\nimport os,time\n"
                          "open(os.path.join(os.environ['FAKE_PIDDIR'], f'{os.getpid()}.pid'),'w').write('h')\ntime.sleep(600)\n")
    os.chmod(hang, 0o755)
    piddir = os.path.join(tmp, "hang"); os.makedirs(piddir)
    t0 = time.time()
    p = subprocess.run([sys.executable, AB, "--a", hang, "--b", hang, "--rounds", "1", "--seeds", "1", "--tag", "hang",
                        "--port", str(base_port + 4), "--no-lock", "--allow-live", "--no-gpu-tools", "--out-dir", tmp, "--start-timeout", "3"],
                       capture_output=True, text=True, env=dict(os.environ, FAKE_PIDDIR=piddir), timeout=60)
    pids = [int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(piddir, "*.pid"))]
    check(p.returncode != 0 and "did not load" in p.stderr, f"start timeout reported ({time.time() - t0:.1f}s)")
    check(bool(pids) and not any(alive(x) for x in pids), "hung server killed")

    print("\n6. clustered noise: per-run offsets must not fake a WIN/LOSS")
    def synth(rng, mode, delta=0.0, rounds=4, nseed=8, drift=0.0):
        prompts = ["chat", "code", "mixed"]; seeds = list(range(1, nseed + 1)); recs = []
        base = {(k, s): 800 * math.exp(0.08 * rng.gauss(0, 1)) for k in prompts for s in seeds}
        for i, side in enumerate(ab.run_order(rounds)):
            off_drift = math.exp(drift * i / (2 * rounds - 1))   # slow drift across the session
            if mode == "gauss":
                off, flip = math.exp(0.03 * rng.gauss(0, 1)), False
            else:                                   # the aidator picture: ~1/3 of servers flip, +3 %
                flip = rng.random() < 0.35; off = 1.03 if flip else 1.0
            for s in seeds:
                for k in prompts:
                    v = base[(k, s)] * off * off_drift * math.exp(0.003 * rng.gauss(0, 1)) * (1 + delta if side == "B" else 1)
                    recs.append(dict(side=side, run=i, prompt=k, seed=s, decode=v, tokens=1500, draft_n=0, draft_acc=0,
                                     path=(f"f{i}" if flip else "c") + k + str(s)))
        return recs, prompts, seeds
    rng = random.Random(7)
    for mode in ("flip", "gauss"):
        n = 200; bad = 0
        for _ in range(n):
            r, pr, sd = synth(rng, mode)
            bad += ab.summarize(r, pr, sd, n_boot=300)[0]["verdict"] in ("WIN", "LOSS")
        check(bad / n <= 0.08, f"A/A with per-run offsets ({mode}, 3 %): WIN/LOSS in {100 * bad / n:.1f}% of {n} (<= ~5 %)")
    n = 200; bad = 0
    for _ in range(n):
        r, pr, sd = synth(rng, "flip", drift=0.04)
        bad += ab.summarize(r, pr, sd, n_boot=300)[0]["verdict"] in ("WIN", "LOSS")
    check(bad / n <= 0.08, f"A/A with flips + 4 % slow drift over the session: WIN/LOSS in {100 * bad / n:.1f}% of {n}")
    r, pr, sd = synth(random.Random(3), "flip")
    r[5]["decode"] = 0
    sm = ab.summarize(r, pr, sd, n_boot=200)[0]
    check(sm["verdict"] == "INVALID" and "INVALID" in sm["verdict_line"], "a failed request makes the verdict INVALID")
    n = 60; win = 0
    for _ in range(n):
        r, pr, sd = synth(rng, "flip", delta=0.05)
        win += ab.summarize(r, pr, sd, n_boot=300)[0]["verdict"] == "WIN"
    check(win / n >= 0.9, f"real +5 % under flip noise still WIN in {100 * win / n:.0f}% of {n}")
    r, pr, sd = synth(random.Random(1), "flip")
    want = {"A": sorted({x["run"] for x in r if x["side"] == "A" and x["path"].startswith("f")}),
            "B": sorted({x["run"] for x in r if x["side"] == "B" and x["path"].startswith("f")})}
    check(ab.flipped_runs(r) == want, f"flipped_runs counts the flipped servers per side ({want})")
    p, res, piddir = run_ab(tmp, "aaflip", [], base_port + 5, env_a=["FAKE_FLIP_P=0.4", "FAKE_PATH_SD=0.08"],
                            env_b=["FAKE_FLIP_P=0.4", "FAKE_PATH_SD=0.08"], seeds=8)
    s = res.get("summary", {})
    check(p.returncode == 0 and "runs flipped off the canonical token path" in p.stdout, "report prints flipped runs per side")
    check(s.get("verdict") == "INCONCLUSIVE", f"fake A/A with per-server flips: INCONCLUSIVE ({s.get('verdict_line')})")
    check(no_survivors(piddir), "no server alive after exit")

    print("\n7. started under a parent flock on its own lock file: no self-deadlock")
    lockf = os.path.join(tmp, "gpu.lock"); open(lockf, "w").close()
    piddir = os.path.join(tmp, "lk"); os.makedirs(piddir)
    try:
        p = subprocess.run(["flock", lockf, sys.executable, AB, "--a", fake, "--b", fake, "--rounds", "1", "--seeds", "1",
                            "--tag", "lk", "--port", str(base_port + 6), "--lock-file", lockf, "--allow-live",
                            "--no-gpu-tools", "--out-dir", tmp, "--settle", "0", "--bootstrap", "200"],
                           capture_output=True, text=True, env=dict(os.environ, FAKE_PIDDIR=piddir), timeout=60)
        check(p.returncode == 0 and "held by my parent" in p.stdout, f"runs under the parent's lock (rc {p.returncode})")
    except subprocess.TimeoutExpired:
        check(False, "hung waiting for its own parent's lock")

    print("\n7b. ancestor has the lock file open but someone else holds the lock: refuse, do not run unlocked")
    holder = subprocess.Popen(["flock", lockf, "sleep", "30"])
    time.sleep(0.5)
    try:
        p = subprocess.run(["bash", "-c", f"exec 9>>{lockf}; {sys.executable} {AB} --a {fake} --b {fake} --rounds 1 --seeds 1 "
                            f"--tag lk2 --port {base_port + 8} --lock-file {lockf} --allow-live --no-gpu-tools --out-dir {tmp}; exit $?"],
                           capture_output=True, text=True, env=dict(os.environ, FAKE_PIDDIR=piddir), timeout=20)
        check(p.returncode != 0 and "not the proven lock holder" in p.stderr, f"refused (rc {p.returncode})")
    except subprocess.TimeoutExpired:
        check(False, "hung instead of refusing")
    holder.kill(); holder.wait()

    print("\n8. first-server guard: no server started within the limit -> exit 3, not sit on the lock")
    code = (f"import importlib.util,sys,time; s=importlib.util.spec_from_file_location('ab',{AB!r}); "
            "ab=importlib.util.module_from_spec(s); s.loader.exec_module(ab); "
            "ab.start_server=lambda *a,**k: time.sleep(60); "
            f"sys.exit(ab.main(['--a',{fake!r},'--b',{fake!r},'--rounds','1','--seeds','1','--tag','guard','--port','{base_port + 7}',"
            f"'--no-lock','--allow-live','--no-gpu-tools','--out-dir',{tmp!r},'--first-server-timeout','2']))")
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        check(p.returncode == 3 and "no server loaded within" in p.stderr and time.time() - t0 < 15,
              f"guard fired (rc {p.returncode}, {time.time() - t0:.1f}s)")
    except subprocess.TimeoutExpired:
        check(False, "guard did not fire")

    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED'}  (artifacts in {tmp})")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
