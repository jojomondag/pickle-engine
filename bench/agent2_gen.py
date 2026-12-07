#!/usr/bin/env python3
"""Generate the frozen histories of real_agent2 (bench/agent2.py): the MODEL acts in a simulated repository.

Why closed loop: a scripted history makes the model copy the script (measured: 0.6-1.4 % free-argument tokens
versus 17 % on the user's real turns, whatever the templates). Real turns are written by the model on top of its
OWN earlier calls; so the history here is too. A simulator answers every call (grep / sed / cat / wc on the frozen
source corpus, job logs that progress turn by turn, GPU state, git, generic output for the rest), a scripted user
gives a new sub-task now and then, and the run stops at the target depth. The result is synthetic (a fake project,
the repo's own source, generated numbers) and is committed to bench/agent2_sessions/ so every machine replays the
SAME histories; the generation itself is not part of the bench.

  python3 bench/agent2_gen.py --port 8097 --seed 1 --depth 175000 --out bench/agent2_sessions/s1.json.gz
  (a server must be listening; GPU job: flock + timeout 1200 on the machine where it runs)
"""
import argparse, fnmatch, gzip, hashlib, json, os, random, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent2 as A  # noqa: E402

SUBTASKS = [
    "Next: run the A/B of {lever} against main on {host} (worker checkout ~/{rdir}), --seeds 8 --rounds 4, and tell me the verdict.",
    "Check that the {lever} build on {host} is current and the tests pass there, then start the round trace for it.",
    "The last {lever} numbers look noisy. Find out why (clocks, other jobs, path flips) before rerunning anything.",
    "Look at how speculation.cpp picks the draft width and whether {lever} changes it; report the relevant lines.",
    "Write the {lever} result into PROGRESS.md (short: numbers, verdict, next step) and commit it on {branch}.",
    "Is anything still running on {host}? Clean up stale servers you started, then queue the next {lever} run.",
    "Compare the {lever} trace with the previous one: class shares of the first rejection and tokens per round.",
    "Run bench/bench.sh for {lever} on {host} and compare every metric with results/best.json.",
    "Grep the serve code for where tool calls are parsed and check {lever} does not touch that path.",
    "Status? Keep going with {lever}; poll the job until it is done and summarise.",
]


# New topics: each brings words the conversation has not seen yet, so the model has to write new text (real
# sessions drift across tools and subsystems; a single narrow topic makes the model copy itself).
DOMAINS = [
    "Write a small Python script tools/plot_rounds.py that reads a round-trace JSON and draws tokens per round as a histogram with matplotlib (save a PNG, no GUI). Then run it on the latest trace.",
    "Add a systemd user timer that runs the nightly bench at 02:30 and mails the summary line; show me the unit files before enabling anything.",
    "The CI log says 'nvcc fatal: Unsupported gpu architecture compute_120a'. Find where the CUDA architectures are set in CMake and propose the fix.",
    "Write a bash function for ~/.bashrc that tails the newest results/*.log and highlights WIN/LOSS lines in colour.",
    "Explain in three sentences, as an echo at the end of a command, what the conversation cache does, after reading its source.",
    "Draft a short section for docs/RESOURCES.md describing how to reach the second GPU box and which directories belong to which worker.",
    "Check disk usage on both machines and delete nothing; list the five biggest directories under ~/scratch and ~/Work with sizes.",
    "Measure how long a cold model load takes on gpu2 (three loads), and print min/median/max seconds.",
    "Convert the last three ab results into one CSV (tag, primary, ci_lo, ci_hi, verdict) with jq, then print it as an aligned table with column -t.",
    "Find every place an environment variable starting with PICKLE_ is read in src/ and write the list (name, file, default) to docs/ENV.md.",
    "The tokenizer test is flaky. Write a loop that runs ctest -R tokenizer twenty times and counts failures.",
    "Set up a Python venv in ~/venvs/plots with numpy and matplotlib, pinned versions, and record the pip freeze in requirements-plots.txt.",
    "Look at the git history of src/engine/speculation.cpp for the last two weeks and summarise which levers were added or removed.",
    "Write a watchdog script that restarts a test server on port 8097 if /v1/models stops answering for 30 seconds; do not start it yet.",
    "Use awk to compute the median and p90 of the 'total=' times in the newest server log, per 100 requests.",
    "Compare the compile flags of the release and debug presets in CMakePresets.json and say which ones matter for kernel speed.",
    "Write a markdown checklist for releasing a new engine build (build, ctest, bench, A/B, desktop confirm, tag, deploy).",
    "Grep the kernels for every __launch_bounds__ and list them with the kernel name and the block size.",
    "Check whether the GPU clocks on gpu2 throttle during a long run: sample nvidia-smi every 5 s for one minute in the background and summarise.",
    "Write a one-off Python check that the frozen prompt files in ~/scratch are valid JSON lines and count messages per file.",
    "Create a git worktree for a new branch {lever}-v2 next to the repo, build it, and print the binary size difference.",
    "Find the slowest test in the ctest suite and show its runtime and what it covers.",
    "Prepare a tmux layout script: one pane tailing the bench log, one running nvidia-smi dmon, one free shell.",
    "Write a regex that matches every 'done prompt=' line of the server log and extracts prompt, completion, decode tok/s and spec counts; test it with grep -oE.",
    "Look for TODO and FIXME comments in src/ and group them by directory with counts.",
    "Summarise in an echo what changed between the last two bench JSON files, metric by metric, with arrows for up/down.",
    "Write a tiny HTTP client in Python (urllib only) that sends one chat request with a tool schema and prints the tool call it gets back.",
    "Check the size of every checkpoint under ~/Work/basalt-test/ckpt and whether any file is duplicated (same size and md5).",
    "Rebase {branch} on origin/main, resolve conflicts if any, and re-run the unit tests.",
    "Write a short shell script bench/quick.sh that builds, runs ctest and one bench pass, and exits non-zero on any failure.",
]


class Sim:
    def __init__(self, rng, W):
        self.rng, self.W = rng, W
        self.turn = 0
        self.jobs = {}           # tag -> (start turn, length in turns)
        self.last_cmds = []

    # ----------------------------------------------------------------- virtual file system
    def vfs(self):
        """Every path that exists: the repo's own file names, generated result files of the session's tags."""
        res = []
        for t in set(self.W.tags) | set(self.jobs):
            res += [f"results/ab-{t}.json", f"results/bench-{t}.json"]
        return sorted(set(A.corpus()["__files__"] + res + ["PROGRESS.md", "build/apps/serve", "build/apps/bench"]))

    def norm(self, tok):
        tok = tok.strip("'\"").rstrip("/")
        for pre in (A.ROOT + "/", "./", f"/home/dev/{self.W.rdir}/", "~/work/engine/"):
            if tok.startswith(pre):
                tok = tok[len(pre):]
        return tok

    def listing(self, d, long):
        d = self.norm(d)
        if any(c in d for c in "*?["):
            hits = [p for p in self.vfs() if fnmatch.fnmatch(p, d)]
            return "\n".join(self._long(hits) if long else hits) if hits else f"ls: cannot access '{d}': No such file or directory"
        if d in self.vfs():
            return "\n".join(self._long([d]) if long else [d])
        d = "" if d in (".", A.ROOT, "") else d + "/"
        names = sorted({p[len(d):].split("/")[0] + ("/" if "/" in p[len(d):] else "") for p in self.vfs() if p.startswith(d)})
        if not names:
            return f"ls: cannot access '{d}': No such file or directory"
        if not long:
            return "\n".join(names)
        rng = self.rng
        return "\n".join(f"{'drwxr-xr-x' if n.endswith('/') else '-rw-r--r--'} 1 dev dev {rng.randint(400, 90000):6d} "
                         f"Dec  {rng.randint(5, 7)} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} {n}" for n in names)

    def _long(self, names):
        rng = self.rng
        return [f"-rw-r--r-- 1 dev dev {len(self.file_text(n) or '') or rng.randint(400, 90000):6d} Dec  {rng.randint(5, 7)} "
                f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} {n}" for n in names]

    def vfile(self, s):
        """The first existing file named in a command."""
        for w in re.findall(r"[\w./~-]+\.(?:json|py|cpp|cu|cuh|h|md|txt|sh)\b", s):
            if self.file_text(w) is not None:
                return self.norm(w)
        return None

    def python_out(self, s):
        """Output of a python snippet / jq call that reads a file: shaped by what the code asks for."""
        rng = self.rng
        f = self.vfile(s)
        if f is None:
            m = re.search(r"open\(['\"]([^'\"]+)", s)
            if m:
                return (f"Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\n"
                        f"FileNotFoundError: [Errno 2] No such file or directory: '{m.group(1)}'")
            return A._fake_out(self.W, rng.randint(1, 5))
        txt = self.file_text(f)
        if f.endswith(".json"):
            d = json.loads(txt)
            if "keys" in s:
                return str(list(d.keys()))
            m = re.search(r"\[['\"](\w+)['\"]\](?:\[['\"](\w+)['\"]\])?", s) or re.search(r"jq\s+['\"]?\.(\w+)(?:\.(\w+))?", s)
            if m and m.group(1) in d:
                v = d[m.group(1)]
                if m.group(2) and isinstance(v, dict):
                    v = v.get(m.group(2), None)
                    if v is None:
                        return f"Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nKeyError: '{m.group(2)}'"
                return json.dumps(v, indent=1) if not isinstance(v, (int, float, str)) else str(v)
            if m:
                return f"Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nKeyError: '{m.group(1)}'"
            return txt
        if "len(" in s:
            return str(len(txt))
        return "\n".join(txt.split("\n")[:40])

    def result_json(self, path):
        rng, t = self.rng, re.sub(r"^results/(ab|bench)-|\.json$", "", path)
        if "/bench-" in path:
            return json.dumps({"pickle": {"qa": rng.randint(18, 20), "code": rng.randint(4, 5), "svg": rng.randint(1180, 1290),
                                          "codegen": rng.randint(990, 1060), "chat": rng.randint(480, 520),
                                          "prose": rng.randint(390, 420), "prefill": rng.randint(16800, 17600),
                                          "real": round(rng.uniform(600, 760), 1)}}, indent=1)
        g = rng.uniform(-3, 4)
        return json.dumps({"meta": {"tag": t, "rounds": 4, "seeds": list(range(1, 9))},
                           "summary": {"primary": round(1 + g / 100, 4), "ci": [round(1 + (g - 2.1) / 100, 4), round(1 + (g + 2) / 100, 4)],
                                       "n_pairs": 96, "verdict": "WIN" if g > 2.1 else ("LOSS" if g < -2.1 else "INCONCLUSIVE")},
                           "runs": [{"side": "ABBA"[i % 4], "tok_s": round(rng.uniform(820, 960), 1), "load_s": round(rng.uniform(18, 40), 1)}
                                    for i in range(8)]}, indent=1)

    def file_text(self, path):
        path = self.norm(path)
        if path in A.corpus():
            return A.corpus()[path]
        if path.startswith("results/") and path in self.vfs():
            return self.result_json(path)
        if path == "PROGRESS.md":
            return "\n\n".join(A.commit_msg(self.rng, 3) for _ in range(6))
        if path in self.vfs():   # a repo file outside the frozen corpus: a stable stand-in of the same kind
            ext = path.rsplit(".", 1)[-1]
            fam = {"py": ("py",), "h": ("h", "cpp", "cu"), "cuh": ("cu", "h"), "cu": ("cu", "cpp"), "cpp": ("cpp", "h")}.get(ext)
            if fam is None:
                return "\n\n".join(A.commit_msg(random.Random(path), 3) for _ in range(8))
            pool = [p for p in A.source_files() if p.rsplit(".", 1)[-1] in fam]
            src = pool[int(hashlib.md5(path.encode()).hexdigest(), 16) % len(pool)]
            return A.corpus()[src]
        return None

    # ----------------------------------------------------------------- helpers
    def corpus_path(self, tok):
        tok = tok.strip("'\"")
        for p in A.source_files():
            if tok.endswith(p) or tok == p.rsplit("/", 1)[-1]:
                return p
        return None

    def job_lines(self, tag, n=4):
        rng = self.rng
        if tag not in self.jobs:
            self.jobs[tag] = (self.turn - rng.randint(0, 6), rng.randint(3, 8))
        st, ln = self.jobs[tag]
        done = self.turn - st >= ln
        W = self.W
        old = W.tag
        W.tag = tag
        rep = A._ab_report(rng, W, done).split("\n")
        W.tag = old
        return "\n".join(rep[-n:])

    def tag_in(self, s):
        m = re.search(r"(?:scratch/|ab-|bench-|--tag )([A-Za-z0-9][A-Za-z0-9_.-]*?)(?:\.log|\.json|/|\s|'|\"|$)", s)
        return m.group(1) if m else self.W.tag

    # ----------------------------------------------------------------- one shell segment
    def seg(self, s):
        out = self._seg(s)
        for m in re.finditer(r"\|\s*(head|tail)\s+-n?\s*(\d+)|\|\s*(wc -l)", s):
            ls = out.split("\n") if out else []
            if m.group(3):
                out = str(len(ls))
            elif m.group(1) == "head":
                out = "\n".join(ls[:int(m.group(2))])
            else:
                out = "\n".join(ls[-int(m.group(2)):])
        return out

    def _seg(self, s):
        rng, W = self.rng, self.W
        s = s.strip()
        if not s or s.startswith("cd ") or s in ("echo", "true") or s.startswith(("sleep", "export ")):
            return ""
        m = re.match(r"ssh\s+\S+\s+(['\"])(.*)\1\s*$", s, re.S)
        if m:
            return self.bash(m.group(2))
        if s.startswith("echo"):
            m = re.match(r"echo\s+(-e\s+)?(['\"]?)(.*?)\2(\s*[>|].*)?$", s, re.S)
            return m.group(3) if m else s[5:]
        words = s.split()
        files = []
        for w in words[1:]:
            w = w.strip("'\"")
            if not w.startswith("-") and "/" in w or "." in w:
                n = self.norm(w)
                if n in self.vfs() and n not in files:
                    files.append(n)
        head = words[0]
        if head in ("grep", "rg") or (" grep " in s and files):
            pat = re.search(r"""(?:-\w+\s+)*(['"])(.+?)\1""", s)
            pat = pat.group(2) if pat else (words[-2] if len(words) > 2 else "x")
            try:
                rx = re.compile(pat.replace("\\|", "|"))
            except re.error:
                rx = re.compile(re.escape(pat))
            targets = files or ([p for p in self.vfs() if any(p.startswith(self.norm(w) + "/") for w in words[1:] if not w.startswith("-"))]
                                if "-r" in s else [])
            if not targets:
                if re.search(r"\.log|scratch|results", s):
                    return self.job_lines(self.tag_in(s), rng.randint(1, 4))
                return ""
            hits = []
            for p in targets:
                for i, l in enumerate((self.file_text(p) or "").split("\n")):
                    if rx.search(l):
                        hits.append((f"{p}:" if len(targets) > 1 else "") + (f"{i + 1}:" if "-n" in s or "-rn" in s else "") + l)
            if re.search(r"\s-\w*c", s):
                return str(len(hits))
            k = re.search(r"head -(\d+)", s)
            return "\n".join(hits[:int(k.group(1)) if k else 40])
        if head == "sed" and files:
            m = re.search(r"(\d+),(\+?)(\d+)p", s)
            if m:
                a = int(m.group(1)); b = a + int(m.group(3)) if m.group(2) else int(m.group(3))
                return "\n".join(self.file_text(files[0]).split("\n")[a - 1:min(b, a + 150)])
        if head == "ls":
            ds = [w for w in words[1:] if not w.startswith("-") and w not in ("|", "2>/dev/null")] or ["."]
            return "\n".join(self.listing(d, any(w.startswith("-") and "l" in w for w in words[1:])) for d in ds[:3])
        if head == "find":
            m = re.search(r"-name\s+['\"]?([^'\"\s]+)", s)
            pat = m.group(1) if m else "*"
            base = self.norm(words[1]) if len(words) > 1 and not words[1].startswith("-") else "."
            hits = [p for p in self.vfs() if (base in (".", "") or p.startswith(base)) and fnmatch.fnmatch(p.rsplit("/", 1)[-1], pat)]
            return "\n".join("./" + p for p in hits[:40])
        if head in ("cat", "head", "tail", "less") and not files:
            for w in words[1:]:
                txt = self.file_text(w) if not w.startswith("-") else None
                if txt is not None:
                    ls = txt.split("\n")
                    k = re.search(r"-n?\s*(\d+)", s)
                    n = int(k.group(1)) if k else 80
                    return "\n".join(ls[-n:] if head == "tail" else ls[:min(n, 150)])
            if any(w.endswith((".json", ".md", ".py", ".cpp", ".cu", ".h")) for w in words[1:]) and not re.search(r"\.log", s):
                w = next(w for w in words[1:] if w.endswith((".json", ".md", ".py", ".cpp", ".cu", ".h")))
                return f"{head}: {w}: No such file or directory"
        if head in ("cat", "head", "tail") and files:
            ls = self.file_text(files[0]).split("\n")
            k = re.search(r"-n?\s*(\d+)", s)
            n = int(k.group(1)) if k else 60
            return "\n".join(ls[-n:] if head == "tail" else ls[:min(n, 150)])
        if head == "wc" and files:
            return "\n".join(f"{len(self.file_text(p)) if '-c' in s else len(self.file_text(p).splitlines()):6d} {p}" for p in files)
        if head in ("tail", "cat", "head", "grep", "awk", "less") or re.search(r"\.log\b", s):
            return self.job_lines(self.tag_in(s), rng.randint(2, 6))
        if head == "nvidia-smi":
            busy = any(self.turn - st < ln for st, ln in self.jobs.values())
            return f"{rng.randint(90, 100) if busy else 0} %, {rng.randint(29000, 31500) if busy else 1} MiB, {rng.randint(45, 78)}, {rng.uniform(80, 560):.2f} W"
        if head == "git":
            if "commit" in s or "push" in s:
                old, W.sha = W.sha, rng.getrandbits(28)
                return f"To github.com:dev/engine.git\n   {old:07x}..{W.sha:07x}  {W.branch} -> {W.branch}" if "push" in s else \
                    f"[{W.branch} {W.sha:07x}] {A.commit_msg(rng, 0)[:60]}\n {rng.randint(1, 4)} files changed"
            if "log" in s:
                return "\n".join(f"{rng.getrandbits(28):07x} {A.commit_msg(rng, 0)}" for _ in range(rng.randint(3, 8)))
            if "status" in s or "diff" in s:
                return "\n".join(f" M {p}" for p in W.files[:rng.randint(0, 3)])
            return ""
        if "on-remote" in s or "ab.py" in s or "bench.sh" in s or "trace.py" in s:
            tag = self.tag_in(s)
            W.tags = (W.tags + [tag])[-6:]
            self.jobs[tag] = (self.turn, rng.randint(3, 8))
            if "&" in s or "nohup" in s:
                return f"started {tag} on {A.HOST} (pid {rng.randint(10000, 99999)})"
            return self.job_lines(tag, 6)
        if head in ("cmake", "make", "ninja", "ctest") or "cmake" in s:
            n = rng.randint(90, 130)
            return (f"[{n - 1}/{n}] Linking CXX static library src/libengine.a\n[{n}/{n}] Linking CXX executable apps/serve"
                    if "ctest" not in s else f"100% tests passed, 0 tests failed out of {rng.randint(20, 40)}")
        if head in ("xxd", "od", "hexdump", "file", "stat", "md5sum", "sha256sum") or (head == "wc" and self.vfile(s)):
            f = self.vfile(s)
            if f is None:
                return f"{head}: cannot open: No such file or directory"
            txt = self.file_text(f)
            if head == "file":
                return f"{f}: {'JSON text data' if f.endswith('.json') else 'C++ source, ASCII text' if f.endswith(('.h', '.cpp', '.cu')) else 'ASCII text'}"
            if head == "wc":
                return f"{len(txt) if '-c' in s else len(txt.splitlines())} {f}"
            if head in ("xxd", "od", "hexdump"):
                b = txt[:160].encode()
                return "\n".join(f"{i:08x}: " + " ".join(f"{x:02x}" for x in b[i:i + 16]) + "  " +
                                 "".join(chr(x) if 32 <= x < 127 else "." for x in b[i:i + 16]) for i in range(0, len(b), 16))
            if head == "stat":
                return f"  File: {f}\n  Size: {len(txt)}\tBlocks: {len(txt) // 512 + 1}\tIO Block: 4096   regular file\nModify: 2026-12-07 0{rng.randint(0, 3)}:{rng.randint(10, 59)}:{rng.randint(10, 59)}.000000000 +0000"
            return f"{hashlib.md5(txt.encode()).hexdigest()}  {f}"
        if head in ("python3", "python", "jq") or "python3" in s:
            if self.vfile(s) or "open(" in s:
                return self.python_out(s)
            if rng.random() < 0.15:
                return f"Traceback (most recent call last):\n  File \"<stdin>\", line {rng.randint(1, 6)}, in <module>\nKeyError: '{rng.choice(['summary', 'runs', 'tok_s', 'pickle', 'ci'])}'"
            return A._fake_out(W, rng.randint(1, 6))
        if head in ("du", "stat", "df", "free", "uptime", "date", "ps", "pgrep", "curl", "which", "test"):
            return A._fake_out(W, rng.randint(1, 5))
        return A._fake_out(W, rng.randint(0, 3)) if rng.random() < 0.6 else ""

    def bash(self, cmd):
        # split on newlines and top-level ; && || (quotes respected roughly)
        segs, cur, q = [], "", None
        i = 0
        while i < len(cmd):
            c = cmd[i]
            if q:
                cur += c
                if c == q:
                    q = None
            elif c in "'\"":
                q = c; cur += c
            elif c == "\n" or c == ";":
                segs.append(cur); cur = ""
            elif cmd.startswith("&&", i) or cmd.startswith("||", i):
                segs.append(cur); cur = ""; i += 1
            else:
                cur += c
            i += 1
        segs.append(cur)
        if "<<" in cmd:      # heredoc script: one result for the whole thing
            return self.python_out(cmd) if "python" in cmd else A._fake_out(self.W, self.rng.randint(1, 4))
        out = [o for o in (self.seg(x) for x in segs) if o]
        return "\n".join(out)

    def answer(self, name, args):
        rng, W = self.rng, self.W
        self.turn += 1
        if name == "bash":
            cmd = str(args.get("command", ""))
            self.last_cmds = (self.last_cmds + [cmd])[-8:]
            if len(self.last_cmds) >= 5 and len(set(self.last_cmds[-5:])) == 1:   # stuck polling: the job ends
                for t in list(self.jobs):
                    self.jobs[t] = (self.turn - 99, 1)
            out = self.bash(cmd)
            return (out or "(no output)")[:rng.choice([3000, 6000, 12000])]
        if name == "read":
            txt = self.file_text(str(args.get("path", "")))
            if txt is None:
                return f"ENOENT: no such file or directory, open '{args.get('path')}'"
            try:
                off = int(float(args.get("offset") or 1)); lim = int(float(args.get("limit") or 200))
            except ValueError:
                off, lim = 1, 200
            return "\n".join(txt.split("\n")[off - 1:off - 1 + min(lim, 300)])
        if name == "edit":
            p = self.corpus_path(str(args.get("path", "")))
            return f"Successfully replaced 1 block(s) in {args.get('path')}." if p and rng.random() < 0.85 else \
                "Could not find the exact text in the file. The old text must match exactly including all whitespace and newlines."
        if name == "write":
            return f"Successfully wrote {len(str(args.get('content', '')))} bytes to {args.get('path')}"
        if name == "wait_for":
            return f"done after {rng.randint(60, 900)} s\n" + self.job_lines(self.tag_in(json.dumps(args)), 5)
        return f"Error: unknown tool {name}"


def post(port, body, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--depth", type=int, default=175000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seconds", type=float, default=1100)
    ap.add_argument("--nudge-min", type=int, default=8)
    ap.add_argument("--nudge-max", type=int, default=20)
    ap.add_argument("--domain-share", type=float, default=0.7, help="share of user nudges that open a new topic")
    a = ap.parse_args()
    rng = random.Random(a.seed * 104729)
    W = A.World(rng)
    sim = Sim(rng, W)
    task = A.TASKS[a.seed % len(A.TASKS)].format(lever=W.lever, branch=W.branch, host=A.HOST, rdir=W.rdir)
    msgs = [{"role": "system", "content": A.SYSTEM}, {"role": "user", "content": task}]
    meta = []     # per assistant message: prompt tokens at that point
    t0, prompt, i, nudge = time.time(), 0, 0, rng.randint(a.nudge_min, a.nudge_max)
    domains = rng.sample(DOMAINS, len(DOMAINS))
    while prompt < a.depth and time.time() - t0 < a.max_seconds:
        body = {"model": "qwen4-35b-a3b", "messages": msgs, "tools": A.TOOLS, "max_tokens": 1024, "seed": a.seed * 100000 + i,
                "temperature": 0.7, "top_p": 0.8, "top_k": 20, "enable_thinking": False, "reasoning_effort": "none"}
        r = post(a.port, body)
        prompt = r.get("usage", {}).get("prompt_tokens", prompt)
        m = r["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if calls:
            msg["tool_calls"] = [{"id": f"call_{i}_{k}", "type": "function", "function": {
                "name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for k, c in enumerate(calls)]
        msgs.append(msg)
        meta.append({"index": len(msgs) - 1, "prompt_tokens": prompt})
        for k, c in enumerate(calls):
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except ValueError:
                args = {}
            msgs.append({"role": "tool", "tool_call_id": f"call_{i}_{k}", "content": sim.answer(c["function"]["name"], args)})
        i += 1
        nudge -= 1
        stuck = len(sim.last_cmds) >= 2 and len(set(sim.last_cmds[-2:])) == 1 and not re.search(r"tail|\.log|nvidia|pgrep|sleep", sim.last_cmds[-1])
        if not calls or nudge <= 0 or stuck:
            W.lever = rng.choice(A.LEVERS)
            W.branch = f"w{W.w}-{W.lever}"
            W.new_tag()
            if not domains:
                domains = rng.sample(DOMAINS, len(DOMAINS))
            pool = domains if rng.random() < a.domain_share else SUBTASKS
            text = (pool.pop() if pool is domains else rng.choice(SUBTASKS))
            msgs.append({"role": "user", "content": text.format(lever=W.lever, host=A.HOST, rdir=W.rdir, branch=W.branch)})
            nudge = rng.randint(a.nudge_min, a.nudge_max)
        if i % 25 == 0:
            print(f"turn {i} prompt {prompt} elapsed {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write(json.dumps({"seed": a.seed, "messages": msgs, "assistant": meta, "tools": A.TOOLS}).encode())
    print(f"wrote {a.out}: {len(msgs)} messages, {i} turns, prompt {prompt}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
