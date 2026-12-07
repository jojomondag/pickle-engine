#!/usr/bin/env python3
"""real_agent2: a SYNTHETIC agent workload with the shape of the user's real Fast Friend turns.

Why: real_agent (bench.py) writes 72 % XML structure tokens; real turns write 14 % (PROGRESS.md, "round trace
of real tool-call turns"). Every draft lever was being sized on the wrong shape. real_agent2 is built so the
MODEL writes the real mix: mostly one bash call per turn of the form `cd <root> && <command>`, whose arguments
copy paths / identifiers / earlier commands from the prompt (~60 % of output tokens) and add free text (~17 %),
with ~30 % of turns re-issuing the previous polling command. Shape parameters come from aggregates of the
recorded turns (tools/real_shape.py, never their text): output median ~110-160 tokens, bash 94 % of calls,
prompt 60-180K tokens, a new-message delta of ~20-600 tokens per turn, 0-12 % thinking.

All content is synthetic: tool results are slices of this repo's own source (bench/agent2_corpus.json.gz,
a frozen snapshot so the workload does not drift with the code) and command outputs generated from a seeded
PRNG. Nothing private.

Open loop, like the real replay (bench/real_round_trace.py): a session is a scripted history of steps; turn t's
prompt is the history plus the next t scripted steps (each step = one assistant tool call + its tool result,
the delta). The model's own sampled reply is measured, never fed back, so every server sees the same prompts.

  bench/agent2.py export OUTDIR [--sessions 3] [--turns 16]   write session*.jsonl for real_round_trace.py run
  bench/agent2.py stats                                           print the scripted history's own shape
"""
import gzip, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/dev/work/engine"
HOST = "gpu2"
CHARS_PER_TOKEN = 3.2          # sizing only (prompt_tokens comes back from the server)
DEPTHS = [int(x) for x in os.environ.get("PICKLE_AGENT2_DEPTHS", "75000,120000,165000").split(",") if x]
TURNS = int(os.environ.get("PICKLE_AGENT2_TURNS", "16"))
_CORPUS = None


def corpus():
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = json.loads(gzip.open(os.path.join(HERE, "agent2_corpus.json.gz")).read())
    return _CORPUS


def source_files():
    return sorted(k for k in corpus() if not k.startswith("__"))


def commit_msg(rng, body_lines=None):
    """A real commit message of this repo (subject + up to 3 body lines): diverse natural language."""
    lines = rng.choice(corpus()["__commits__"]).split("\n")
    n = rng.choice([0, 0, 1, 2, 3]) if body_lines is None else body_lines
    return "\n".join(lines[:1 + n])


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": p, "required": r}}} for n, d, p, r in [
    ("read", "Read the contents of a file. Supports text files. For text files, output is truncated to 2000 lines. "
             "Use offset/limit for large files.",
     {"path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
      "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
      "limit": {"type": "number", "description": "Maximum number of lines to read"}}, ["path"]),
    ("bash", "Execute a bash command in the current working directory. Returns stdout and stderr. Output is "
             "truncated to the last 2000 lines or 50KB. Optionally provide a timeout in seconds.",
     {"command": {"type": "string", "description": "Bash command to execute"},
      "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"}}, ["command"]),
    ("edit", "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
             "non-overlapping region of the original file.",
     {"path": {"type": "string", "description": "Path to the file to edit"},
      "edits": {"type": "array", "items": {"type": "object", "properties": {
          "oldText": {"type": "string"}, "newText": {"type": "string"}}, "required": ["oldText", "newText"]}}},
     ["path", "edits"]),
    ("write", "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
     {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    ("wait_for", "Wait until a background job finishes or a log line appears, without polling by hand.",
     {"target": {"type": "string", "description": "shell test that succeeds when done"},
      "log": {"type": "string"}, "max_seconds": {"type": "number"}, "note": {"type": "string"}}, ["target"]),
]]

SYSTEM = f"""You are an expert coding assistant operating inside pi, a coding agent harness. You help users by \
reading files, executing commands, editing code, and writing new files.

Available tools:
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files
- wait_for: Wait for a background job or a log line

Guidelines:
- Use bash for file operations like ls, rg, find
- Use read to examine files instead of cat or sed.
- Use edit for precise changes (edits[].oldText must match exactly)
- Be concise in your responses
- Show file paths clearly when working with files

# Project
You work on an LLM inference engine (C++/CUDA) in {ROOT}. A second GPU machine is reachable as `ssh {HOST}`; \
its checkouts live under ~/work/ (one per worker: engine-w1 .. engine-w6, never ~/work/engine there).
- Build: `cmake --build build -j 16`. Tests: `cd build && ctest --output-on-failure`.
- Benchmarks on {HOST}: `PICKLE_REMOTE_DIR=work/engine-wN bench/on-remote '<cmd>'` syncs this tree and runs \
the command there under the GPU lock. `bench/ab.py` is a paired A/B of two builds; use `--seeds 8 --rounds 4`.
- GPU jobs: `flock $HOME/.gpu.lock timeout 1200 <cmd>`; no single test over 20 minutes.
- Commit at every milestone on your branch and push; never force-push.
- Results go to results/*.json; analysis tools are in tools/.
- Every reply is one tool call until the task is done. Keep prose short.
- Narrate inside your commands: start each bash command (and each section of a longer one) with an echo line that \
says, in your own words, what the last result told you and what you check next. The user follows the work through \
these lines.

Current date: 2026-12-07
Current working directory: {ROOT}
"""

LEVERS = ["lookup-choice", "splice-tail", "draft-width", "screen-top4", "kv-fp8", "graph-reuse", "exact-head",
          "fast-path", "ngram-cache", "tree-verify", "early-exit", "accept-calib", "pdl-overlap", "moe-fuse"]
WORDS = ("cache index token buffer stream parser config router engine kernel block layer shard queue worker "
         "session snapshot prefix decode verify draft accept graph launch tensor weight scale").split()
METRICS = ["real", "svg", "codegen", "chat", "prose", "prefill", "tok/round", "turn wall", "accept", "decode"]
IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{6,}\b")
ENVS = ["PICKLE_SPEC_K=6", "PICKLE_SCREEN_TOP4=1", "PICKLE_LOOKUP_MIN=3", "PICKLE_PDL=1", "PICKLE_DET_WARMUP=1",
        "PICKLE_GREEDY_NO_INJECT=1", "PICKLE_SPLICE=1", "PICKLE_QSA_FIXED_SPLITS=1", "PICKLE_ROUND_TRACE=1"]


class World:
    """Per-session state: the files touched, the current job, branch and worker."""

    def __init__(self, rng):
        self.rng = rng
        self.w = rng.randint(1, 6)
        self.lever = rng.choice(LEVERS)
        self.branch = f"w{self.w}-{self.lever}"
        self.rdir = f"work/engine-w{self.w}"
        self.files = rng.sample(source_files(), 6)
        self.tag = f"{self.lever}-{rng.randint(1, 9)}"
        self.tags = [self.tag]
        self.run = 0
        self.poll_cmd = None
        self.sha = rng.getrandbits(28)
        self.last_grep = None     # (file, line number) of the last grep hit, for a following sed/read
        self.idents = []
        self.error = False

    def file(self):
        return self.rng.choice(self.files)

    def ident(self, f=None):
        f = f or self.file()
        ids = [m.group(0) for m in IDENT.finditer(corpus()[f])]
        x = self.rng.choice(ids)
        self.idents = (self.idents + [x])[-12:]
        self.last_id = x
        return x

    def old_ident(self):
        if self.idents and self.rng.random() < 0.6:
            self.last_id = self.rng.choice(self.idents)
            return self.last_id
        return self.ident()

    def new_tag(self):
        self.run += 1
        self.tag = f"{self.lever}-{self.rng.choice(['ab', 'aa', 'trace', 'k6', 'fix', 'v2', 'desk', 'gate'])}{self.run}"
        self.tags = (self.tags + [self.tag])[-6:]

    def old_tag(self):
        return self.rng.choice(self.tags)


def _lines(path):
    return corpus()[path].split("\n")


def _sentence(rng, W):
    """One sentence of a progress note / commit body: generated, varied, numbers inside."""
    m = rng.choice(METRICS)
    return rng.choice([
        f"{W.lever} {rng.choice(['moves', 'changes', 'shifts', 'costs'])} {m} by {rng.uniform(-4, 6):+.1f} % on "
        f"{rng.choice(['aidator', HOST, 'the desktop'])} ({rng.randint(3, 10)} runs, spread {rng.uniform(0.3, 3):.1f} %)",
        f"the {rng.choice(WORDS)} {rng.choice(WORDS)} path {rng.choice(['still', 'now', 'no longer'])} "
        f"{rng.choice(['dominates', 'shows up in', 'explains'])} {rng.randint(5, 60)} % of the {m} gap",
        f"A/A floor at --seeds 8 --rounds 4 is {rng.uniform(0.8, 3.5):.1f} %, so anything under that is noise",
        f"acceptance at the first rejection drops to {rng.uniform(0.5, 0.95):.2f} when the {rng.choice(WORDS)} "
        f"is longer than {rng.choice([4, 8, 16, 32])} tokens",
        f"keep {W.branch} unmerged until the desktop confirms the sign ({rng.choice(['same', 'opposite'])} so far)",
        f"next: {rng.choice(['rerun', 'bisect', 'trace', 'profile'])} {rng.choice(WORDS)} with "
        f"{rng.choice(ENVS)} and compare against {W.old_tag()}",
    ])


_VOCAB = None


def vocab():
    """English words from the corpus' comments and commit messages (labels, grep patterns): a wide vocabulary."""
    global _VOCAB
    if _VOCAB is None:
        text = " ".join(corpus()["__commits__"]) + " ".join(
            l.split("//", 1)[1] for f in source_files() for l in _lines(f) if "//" in l)
        c = {}
        for w in re.findall(r"\b[a-z]{4,12}\b", text):
            c[w] = c.get(w, 0) + 1
        _VOCAB = sorted(w for w, n in c.items() if n >= 2)
    return _VOCAB


LOGWORDS = ["error", "fail", "done", "verdict", "tok/s", "accept", "rounds", "WIN", "LOSS", "Traceback", "OOM", "killed",
            "timeout", "BENCH_DONE", "warning", "loaded", "request", "prefill", "decode", "spec=", "ttft", "ready",
            "CUDA", "abort", "nan", "pairs", "INCONCLUSIVE", "wrote", "elapsed", "load", "snapshot", "miss"]
GPU_FIELDS = ["utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw", "clocks.sm",
              "clocks.mem", "pstate", "fan.speed", "clocks_throttle_reasons.active"]


_PHRASES = None


def phrases():
    """Natural-language lines (source comments and commit subjects of this repo), for echo section labels."""
    global _PHRASES
    if _PHRASES is None:
        out = set()
        for f in source_files():
            for l in _lines(f):
                m = re.search(r"(?://|#)\s*([A-Za-z][^\"'`$\\]{18,90})$", l.strip())
                if m and " " in m.group(1) and not m.group(1).startswith(("include", "pragma", "define")):
                    out.add(m.group(1).rstrip(" .:;"))
        for c in corpus()["__commits__"]:
            sub = c.split("\n")[0]
            if 18 <= len(sub) <= 90 and not re.search(r"[\"'`$\\]", sub):
                out.add(sub)
        _PHRASES = sorted(out)
    return _PHRASES


def _label(rng):
    p = rng.choice(phrases())
    return f"{rng.choice(['==', '==', '===', '---'])} {p[0].lower() + p[1:]}:"


def _logfile(W):
    rng = W.rng
    t = W.old_tag()
    return rng.choice([f"~/scratch/{t}.log", f"~/scratch/{t}/run.log", f"results/ab-{t}.00A.server.log",
                       f"~/.cache/serve-{rng.choice(['w1', 'w2', 'w3', 'live'])}.log", f"~/scratch/{t}/{rng.choice(vocab())}.out"])


def _pipe_tail(rng):
    return rng.choice(["", f" | tail -{rng.choice([2, 3, 5, 8, 12])}", f" | head -{rng.choice([3, 5, 10, 20])}", " | wc -l",
                       " | sort | uniq -c | sort -rn | head", f" | cut -c1-{rng.choice([80, 120, 160, 200])}",
                       f" | awk '{{print ${rng.randint(1, 6)}}}'", " | sort -u"])


def _cmd_piece(W):
    """One ad-hoc shell segment, from a wide grammar so compositions (and their 4-grams) rarely repeat."""
    rng = W.rng
    f = W.file()
    t = W.old_tag()
    k = rng.randrange(22)
    W.k, W.f, W.t = k, f, t
    pat = "|".join(rng.sample(LOGWORDS + vocab()[:0], rng.randint(1, 3))) if rng.random() < 0.6 else \
        "|".join(rng.sample(vocab(), rng.randint(1, 2)))
    if k == 0:
        return f'grep -n{rng.choice(["", "i", "c"])} "{W.old_ident()}" {f}{_pipe_tail(rng)}'
    if k == 1:
        return f'grep -E{rng.choice(["", "i", "c", "n"])} "{pat}" {_logfile(W)}{_pipe_tail(rng)}'
    if k == 2:
        return f'echo "{_label(rng)}"'
    if k == 3:
        return f"jq '{rng.choice(['.pickle', '.summary', '.meta', '.runs[0]', '.runs[-1]'])} | {{{', '.join(rng.sample(METRICS[:6] + ['tok_s', 'load_s', 'n'], 3))}}}' results/{rng.choice(['bench', 'ab'])}-{t}.json"
    if k == 4:
        return (f"python3 -c \"import json; d=json.load(open('results/ab-{t}.json')); "
                f"print(d['summary']['{rng.choice(['primary', 'ci', 'verdict', 'n_pairs'])}'], "
                f"[round(r['{rng.choice(['tok_s', 'load_s', 'turn_wall_med'])}'], {rng.randint(1, 3)}) for r in d['runs']])\"")
    if k == 5:
        return f"ls -{rng.choice(['la', 'lt', 'lth', 'ltr'])} {rng.choice(['results/', '~/scratch/', f'~/scratch/{t}/', 'build/apps/'])}{_pipe_tail(rng)}"
    if k == 6:
        n = rng.randint(1, 6)
        return rng.choice([f"awk '/{rng.choice(LOGWORDS)}/ {{n++}} END {{print n+0}}' {_logfile(W)}",
                           f"awk '{{s+=${n}}} END {{printf \"%.1f\\n\", s/NR}}' {_logfile(W)}",
                           f"awk -F'[ :]+' '/{rng.choice(LOGWORDS)}/ {{print ${n}, $NF}}' {_logfile(W)}{_pipe_tail(rng)}",
                           f"awk 'NR>{rng.randint(1, 50)} && /{rng.choice(LOGWORDS)}/' {_logfile(W)}{_pipe_tail(rng)}"])
    if k == 7:
        return f"diff <(jq -S .summary results/ab-{W.old_tag()}.json) <(jq -S .summary results/ab-{t}.json) | head -{rng.choice([10, 20, 30])}"
    if k == 8:
        return f"wc -l {' '.join(rng.sample(W.files, rng.randint(1, 3)))}"
    if k == 9:
        return f"nvidia-smi --query-gpu={','.join(rng.sample(GPU_FIELDS, rng.randint(2, 4)))} --format=csv,noheader"
    if k == 10:
        return f"git log --oneline -{rng.choice([3, 5])} -- {f}"
    if k == 11:
        return f"sed -n '{rng.randint(1, 400)},+{rng.choice([20, 30, 40])}p' {f}"
    if k == 12:
        return f"ps aux | grep -v grep | grep -E '{rng.choice(['serve', 'ab.py', 'bench', 'trace.py', 'ctest'])}|{rng.choice(vocab())}' | awk '{{print $2, $3, $4, $11}}'{_pipe_tail(rng)}"
    if k == 13:
        return f"tail -n {rng.choice([3, 5, 8, 20, 40])} {_logfile(W)}{_pipe_tail(rng)}"
    if k == 14:
        return rng.choice(["date +%H:%M:%S", "uptime", "free -g | head -2", "df -h ~ | tail -1", f"du -sh ~/scratch/{t}"])
    if k == 15:
        return f"find {rng.choice(['results', '~/scratch', 'build'])} -name '*{rng.choice([t, W.lever, 'ab-', 'trace'])}*' -newer {rng.choice(W.files)} | head -{rng.choice([5, 10])}"
    if k == 16:
        return (f"for f in results/{rng.choice(['ab', 'bench'])}-{W.lever}*.json; do echo \"$f $(jq -c '{rng.choice(['.summary.primary', '.pickle.real', '.summary.ci', '.meta.rounds'])}' $f)\"; done{_pipe_tail(rng)}")
    if k == 17:
        return f"stat -c '%y %s %n' {_logfile(W)} {rng.choice(W.files)}"
    if k == 18:
        return f"curl -s -m 3 http://127.0.0.1:{rng.choice([8095, 8097, 8099])}/v1/models | head -c {rng.choice([100, 200, 300])}; echo"
    if k == 19:
        return f"test -f {_logfile(W)} && echo {rng.choice(vocab())} || echo {rng.choice(vocab())}"
    if k == 20:
        return f"grep -rn{rng.choice(['', 'l', 'c'])} '{W.old_ident()}' {f.split('/')[0]}/ --include='*.{f.rsplit('.', 1)[-1]}'{_pipe_tail(rng)}"
    return f"git {rng.choice(['status --short', 'diff --stat', 'branch -v', 'stash list', 'log -1 --format=%H%n%s'])}{_pipe_tail(rng)}"


DESC = {
    0: ["where {i} is used in {b}", "{i} in {b}", "does {b} still reference {i}", "lines with {i} ({b})",
        "{i} call sites in {b}", "how {b} handles {i}"],
    1: ["anything bad in the {t} log", "errors or verdict lines for {t}", "did {t} finish", "{t}: failures so far",
        "scan the {t} log for problems", "last status lines of {t}"],
    3: ["headline numbers of {t}", "{t} result summary", "what {t} measured", "the {t} json, key fields"],
    4: ["{t}: primary, CI and per-run speeds", "per-run tok/s of {t}", "{t} verdict and spread"],
    5: ["newest result files", "what is in scratch now", "latest outputs", "fresh files for {t}"],
    6: ["count matching lines in the {t} log", "mean of the speed column ({t})", "{t} log, filtered"],
    7: ["how {t} differs from the previous run", "summary diff against the earlier tag", "old vs new summary ({t})"],
    8: ["file sizes before editing", "how long these files are", "line counts"],
    9: ["gpu state on this box", "is the GPU idle, clocks and memory", "GPU busy?", "clocks / power / temp"],
    10: ["recent commits touching {b}", "history of {b}", "who changed {b} last"],
    11: ["the code around there in {b}", "read a bit of {b}", "context in {b}"],
    12: ["which jobs are running", "anything still alive", "running processes (serve / ab / trace)"],
    13: ["tail of the {t} log", "latest lines from {t}", "where {t} is now"],
    14: ["time and load", "machine state", "disk / memory left"],
    15: ["result files newer than the last edit", "outputs written since the change", "new files for {t}"],
    16: ["all {lv} results in one view", "every {lv} run so far", "the {lv} series"],
    17: ["when the log and source last changed", "timestamps: log vs source", "is the log fresh"],
    18: ["is a test server up", "server answering?", "port check"],
    19: ["does the {t} log exist", "log present?", "check the log file"],
    20: ["{i} across the tree", "every file with {i}", "where else {i} appears"],
    21: ["working tree state", "git state", "branch and local changes"],
}
PREFIX = ["", "", "", "", "now: ", "first ", "then ", "and ", "quick check, ", "for comparison, ", "again: "]
SUFFIX = ["", "", "", "", " (should be empty)", " before the rerun", " after the fix", f" on {HOST}", " (last 20 min)",
          " to be sure", " - expect 8 runs", " vs main"]


def _desc(W):
    rng = W.rng
    d = rng.choice(DESC.get(W.k, ["{b}"])).format(i=getattr(W, "last_id", "it"), b=W.f.rsplit("/", 1)[-1], t=W.t,
                                                   lv=W.lever)
    return f"{rng.choice(['==', '==', '===', '---'])} {rng.choice(PREFIX)}{d}{rng.choice(SUFFIX)}:"


def _remote(W, body):
    """A share of segments runs on the second machine, inside its worker checkout."""
    return f"ssh {HOST} 'cd {W.rdir} && {body}'" if "'" not in body else f'ssh {HOST} "cd {W.rdir} && {body}"'


def _fake_out(W, n=None):
    rng = W.rng
    rows = []
    for _ in range(n or rng.randint(2, 10)):
        k = rng.random()
        if k < 0.3:
            f = W.file()
            ls = _lines(f)
            i = rng.randrange(len(ls))
            rows.append(f"{f}:{i + 1}:{ls[i]}")
        elif k < 0.55:
            rows.append(f"{rng.choice(METRICS)} {rng.uniform(300, 1300):.1f} {rng.choice(METRICS)} {rng.uniform(0.4, 1.0):.3f}")
        elif k < 0.75:
            rows.append(f"-rw-r--r-- 1 dev dev {rng.randint(900, 99999):6d} Dec  7 0{rng.randint(0, 3)}:{rng.randint(10, 59)} "
                        f"{rng.choice(['ab', 'bench'])}-{W.old_tag()}.json")
        else:
            rows.append(f'  "{rng.choice(METRICS)}": {rng.uniform(0, 1300):.1f},')
    return "\n".join(rows)


def step_inspect(W):
    rng = W.rng
    if rng.random() < 0.5:   # sectioned script: echo "== what this shows:"; cmd, one section per line
        secs = []
        for i in range(rng.choice([1, 2, 2, 3])):
            piece = _cmd_piece(W)
            sec = f'echo "{_desc(W)}"; ' + piece
            if rng.random() < 0.3:
                sec += " 2>/dev/null"
            secs.append(("echo; " if i else "") + sec)
        body = "\n".join(secs)
        if rng.random() < 0.3:
            body = _remote(W, body.replace("'", '"'))
        return ("bash", {"command": f"cd {ROOT} && {body}" if rng.random() < 0.8 else body}), \
            "\n".join(f"{_label(rng)}\n{_fake_out(W, rng.randint(1, 4))}" for _ in range(len(secs)))
    n = rng.choice([1, 2, 2, 3, 3, 4])
    parts = [_cmd_piece(W) for _ in range(n)]
    if rng.random() < 0.4:   # remote part: ssh gpu2 'cd work/engine-wN && a; b'
        k = rng.randint(1, n)
        parts = parts[:-k] + [_remote(W, "; ".join(parts[-k:]))]
    body = parts[0]
    for x in parts[1:]:
        body += rng.choice([" && ", "; ", "; ", " && echo && "]) + x
    return ("bash", {"command": f"cd {ROOT} && {body}"}), _fake_out(W)


def step_grep(W):
    rng = W.rng
    f = W.file()
    lines = _lines(f)
    ident = W.ident(f)
    if rng.random() < 0.3:
        hits = [(p, i + 1, l) for p in W.files for i, l in enumerate(_lines(p)) if ident in l]
        cmd = f'cd {ROOT} && grep -rn "{ident}" {" ".join(sorted({p.split("/")[0] + "/" for p in W.files}))} | head -{rng.choice([20, 30, 40])}'
        out = "\n".join(f"{p}:{n}:{l}" for p, n, l in hits[:30])
        if hits:
            W.last_grep = (hits[0][0], hits[0][1])
    else:
        hits = [(i + 1, l) for i, l in enumerate(lines) if ident in l]
        extra = rng.choice(["", f" -A{rng.randint(2, 6)}", f" -B{rng.randint(1, 4)}", ""])
        cmd = f'cd {ROOT} && grep -n{extra} "{ident}" {f} | head -{rng.choice([20, 30])}'
        out = "\n".join(f"{n}:{l}" for n, l in hits[:30])
        if hits:
            W.last_grep = (f, hits[0][0])
    return ("bash", {"command": cmd}), out or "(no output)"


def step_sed(W):
    rng = W.rng
    if W.last_grep and rng.random() < 0.7:
        f, n = W.last_grep
        a = max(1, n - rng.randint(5, 40))
    else:
        f = W.file()
        a = rng.randint(1, max(2, len(_lines(f)) - 60))
    b = a + rng.choice([30, 40, 60, 80, 120])
    lines = _lines(f)
    if rng.random() < 0.25:
        return ("read", {"path": f"{ROOT}/{f}", "offset": a, "limit": b - a}), "\n".join(lines[a - 1:b])
    return ("bash", {"command": f"cd {ROOT} && sed -n '{a},{b}p' {f}"}), "\n".join(lines[a - 1:b])


def _ab_report(rng, W, done):
    base = rng.uniform(820, 960)
    rows = []
    n = rng.choice([4, 8]) if done else rng.randint(1, 6)
    for i in range(n):
        side = "AB"[i % 2] if (i // 2) % 2 == 0 else "BA"[i % 2]
        rows.append(f"run {i + 1}/8 {side}: {base * rng.uniform(0.97, 1.03):.1f} tok/s over {96 if rng.random() < 0.9 else 95} "
                    f"requests (0 errors), load {rng.uniform(18, 40):.1f}s, elapsed {60 + 95 * i + rng.randint(0, 30)}s")
    if done:
        g = rng.uniform(-3, 4)
        rows += ["", f"pairs 96, same token path in {rng.randint(60, 96)}/96",
                 f"primary: geomean B/A {1 + g / 100:.4f}  95% CI [{1 + (g - 2.1) / 100:.4f}, {1 + (g + 2.0) / 100:.4f}]",
                 f"verdict: {'WIN' if g > 2.1 else ('LOSS' if g < -2.1 else 'INCONCLUSIVE')} ({g:+.1f} %)",
                 f"wrote /home/dev/{W.rdir}/results/ab-{W.tag}.json  ({700 + rng.randint(0, 300)}s)"]
    return "\n".join(rows)


POLLS = [
    "ssh {h} 'tail -{n} ~/scratch/{t}.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'",
    "sleep {s}; ssh {h} 'tail -{n} ~/scratch/{t}.log'",
    "ssh {h} 'grep -c \"^run \" ~/scratch/{t}.log; tail -{n} ~/scratch/{t}.log; pgrep -f \"tag {t}\" >/dev/null && echo running || echo done'",
    "sleep {s} && ssh {h} 'tail -{n} ~/scratch/{t}.log | cut -c1-160'",
]


def step_bench(W):
    rng = W.rng
    W.new_tag()
    k = rng.random()
    envb = " ".join(f"--env-b {e}" for e in rng.sample(ENVS, rng.randint(0, 2)))
    if k < 0.5:
        inner = (f"flock $HOME/.gpu.lock timeout 1200 python3 bench/ab.py --a build/apps/serve --b build-b/apps/serve "
                 f"{envb + ' ' if envb else ''}--seeds 8 --rounds {rng.choice([2, 4])} --tag {W.tag} --no-lock > ~/scratch/{W.tag}.log 2>&1")
        cmd = f"cd {ROOT} && PICKLE_REMOTE_DIR={W.rdir} bench/on-remote 'nohup {inner} &' 2>&1 | tail -3"
        out = f"started ab {W.tag} on {HOST} (pid {rng.randint(10000, 99999)})"
        W.poll_cmd = f"cd {ROOT} && " + rng.choice(POLLS).format(h=HOST, n=rng.choice([3, 4, 6]), s=rng.choice([60, 90, 120, 240]), t=W.tag)
    elif k < 0.8:
        cmd = (f"cd {ROOT} && PICKLE_REMOTE_DIR={W.rdir} timeout 1200 bench/on-remote 'timeout 1200 python3 bench/trace.py "
               f"run ~/scratch/{W.tag} {W.tag} --serve build/apps/serve --variants {rng.choice(['think', 'nothink', 'think,nothink'])}' "
               f"2>&1 | tail -{rng.choice([5, 8, 12])}")
        out = "\n".join([f"think session{s}.jsonl turn {t}" for s in range(3) for t in (15, 16)] +
                        [json.dumps({"requests": 48, "wall_s": round(rng.uniform(120, 300), 1), "prompt_tokens": 48})])
    else:
        env = " ".join(rng.sample(ENVS, rng.randint(0, 2)))
        cmd = (f"cd {ROOT} && {env + ' ' if env else ''}PICKLE_HOST={HOST} PICKLE_REMOTE_DIR={W.rdir} timeout 2400 "
               f"bench/bench.sh {W.tag} 2>&1 | tail -{rng.choice([4, 6])}")
        out = (f"pickle QA {rng.randint(18, 20)}/20  code {rng.randint(4, 5)}/5  svg {rng.randint(1180, 1290)}  "
               f"code-gen {rng.randint(990, 1060)}  chat {rng.randint(480, 520)}  prose {rng.randint(390, 420)}  "
               f"prefill {rng.randint(16800, 17600)} tok/s | REAL real {rng.uniform(600, 760):.1f} tok/s\nBENCH_DONE")
    return ("bash", {"command": cmd}), out


def step_poll(W):
    rng = W.rng
    if W.poll_cmd is None:
        W.new_tag()
        W.poll_cmd = f"cd {ROOT} && " + rng.choice(POLLS).format(h=HOST, n=rng.choice([3, 4, 6]), s=rng.choice([60, 90, 120]), t=W.tag)
    done = rng.random() < 0.25
    out = _ab_report(rng, W, done).split("\n")[-4:]
    if "nvidia-smi" in W.poll_cmd:
        out.append(f"{rng.randint(88, 100)} %, {rng.randint(29000, 31500)} MiB" if not done else "0 %, 1 MiB")
    cmd = W.poll_cmd
    if done:
        W.poll_cmd = None
    return ("bash", {"command": cmd}), "\n".join(out)


def step_git(W):
    rng = W.rng
    k = rng.random()
    if k < 0.5:
        fs = " ".join(rng.sample(W.files, rng.randint(1, 3)))
        msg = commit_msg(rng).replace('"', "'").replace("`", "'").replace("$", "")
        old, W.sha = W.sha, rng.getrandbits(28)
        cmd = f'cd {ROOT} && git add {fs} && git commit -qm "{msg}" && git push -q origin {W.branch} 2>&1 | tail -2'
        out = f"To github.com:dev/engine.git\n   {old:07x}..{W.sha:07x}  {W.branch} -> {W.branch}"
    elif k < 0.75:
        cmd = f"cd {ROOT} && git log --oneline -{rng.choice([5, 8, 10])}" + rng.choice(["", f" {W.branch}", " origin/main"])
        out = "\n".join(f"{rng.getrandbits(28):07x} {commit_msg(rng, 0)}" for _ in range(8))
    else:
        cmd = f"cd {ROOT} && git status --short | head -20 && git diff --stat" + rng.choice(["", " origin/main", f" {W.files[0]}"])
        out = "\n".join(f" M {f}" for f in W.files[:3]) + "\n" + "\n".join(
            f" {f} | {rng.randint(2, 80)} {'+' * rng.randint(2, 20)}{'-' * rng.randint(0, 8)}" for f in W.files[:3])
    return ("bash", {"command": cmd}), out


def step_note(W):
    rng = W.rng
    body = "\n".join([_sentence(rng, W) + "."] + [commit_msg(rng, 3) for _ in range(rng.randint(1, 2))])
    cmd = (f"cd {ROOT} && cat >> PROGRESS.md <<'EOF'\n\n### {W.lever}: {rng.choice(['A/B', 'trace', 'gate', 'note'])} "
           f"{W.tag} ({W.branch})\n{body}\nEOF\ntail -3 PROGRESS.md")
    return ("bash", {"command": cmd}), body.split("\n")[-1]


def step_analysis(W):
    rng = W.rng
    t = W.old_tag()
    cmd = (f"cd {ROOT} && scp -q '{HOST}:~/scratch/{t}/*.trace.jsonl' ~/scratch/{t}/ && python3 tools/round_class.py "
           f"~/scratch/{t}/*.trace.jsonl --pool {t} 2>&1 | grep -A{rng.choice([8, 12, 14])} '=== {t}'")
    rows = [f"=== {t}: 48 requests (0 think), ctx {rng.randint(60, 95)}000-{rng.randint(150, 180)}000, "
            f"{rng.randint(1100, 2100)} rounds, {rng.randint(5000, 8000)} tokens, {rng.uniform(3.7, 4.4):.3f} tok/round"]
    for c in ["xml", "name", "copy", "arg", "eot", "none"]:
        rows.append(f"  {c:18s} {rng.randint(1, 900):7d} {rng.uniform(0, 45):7.1f}% {rng.uniform(0, 45):6.1f}% "
                    f"{rng.randint(40, 4000):8d} {rng.uniform(0.5, 0.98):8.3f}")
    return ("bash", {"command": cmd}), "\n".join(rows)


def step_build(W):
    rng = W.rng
    f = rng.choice(W.files)
    cmd = rng.choice([f"cd {ROOT} && cmake --build build -j 16 2>&1 | tail -{rng.choice([3, 5])} && (cd build && ctest 2>&1 | tail -3)",
                      f"cd {ROOT} && cmake --build build -j 16 2>&1 | grep -E 'error|warning' | head -20",
                      f"cd {ROOT} && PICKLE_REMOTE_DIR={W.rdir} bench/on-remote 'cmake --build build -j 16 2>&1 | tail -2'"])
    n = rng.randint(90, 130)
    out = (f"[{n - 2}/{n}] Building CUDA object {f}.o\n[{n - 1}/{n}] Linking CXX static library src/libengine.a\n"
           f"[{n}/{n}] Linking CXX executable apps/serve\n100% tests passed, 0 tests failed out of {rng.randint(20, 40)}\n"
           f"Total Test time (real) = {rng.uniform(5, 40):.2f} sec")
    return ("bash", {"command": cmd}), out


def step_python(W):
    rng = W.rng
    t, t2 = W.old_tag(), W.old_tag()
    m = rng.choice(["tok_s", "turn_wall_med", "load_s"])
    body = rng.choice([
        f"import json, statistics\nfor t in ['{t}', '{t2}']:\n    d = json.load(open(f'results/ab-{{t}}.json'))\n"
        f"    xs = [r['{m}'] for r in d['runs'] if r['side'] == '{rng.choice('AB')}']\n"
        f"    print(t, round(statistics.mean(xs), 2), round(statistics.pstdev(xs), 2), len(xs))",
        f"import json\nd = json.load(open('results/ab-{t}.json'))\ns = d['summary']\nprint(s['primary'], s['ci'], s['n_pairs'])\n"
        f"for r in d['runs']:\n    print(r['side'], round(r['{m}'], 1), r.get('gpu', {{}}).get('{rng.choice(['clock', 'temp', 'power'])}'))",
        f"import json, glob\nfor f in sorted(glob.glob('results/bench-{W.lever}*.json'))[-{rng.randint(3, 8)}:]:\n"
        f"    p = json.load(open(f))['pickle']\n    print(f[8:], {', '.join(f'p.get({x!r})' for x in rng.sample(METRICS[:6], 3))})",
    ])
    cmd = f"cd {ROOT} && python3 - <<'EOF'\n{body}\nEOF"
    if rng.random() < 0.3:
        W.error = True
        bad = rng.choice(["summary", "runs", m, "pickle", "primary"])
        return ("bash", {"command": cmd}), (f"Traceback (most recent call last):\n  File \"<stdin>\", line {rng.randint(2, 5)}, "
                                            f"in <module>\nKeyError: '{bad}'")
    out = "\n".join(f"{W.old_tag()} {rng.uniform(300, 1300):.2f} {rng.uniform(0, 30):.2f} {rng.randint(4, 96)}"
                    for _ in range(rng.randint(2, 8)))
    return ("bash", {"command": cmd}), out


def step_edit(W):
    rng = W.rng
    f = W.file()
    lines = [l for l in _lines(f) if len(l.strip()) > 20]
    i = rng.randrange(len(lines) - 2)
    old = "\n".join(lines[i:i + rng.randint(1, 3)])
    new = old.replace(" = ", " = /* tuned */ ", 1) if " = " in old else old + "  // checked"
    return ("edit", {"path": f"{ROOT}/{f}", "edits": [{"oldText": old, "newText": new}]}), \
        f"Successfully replaced 1 block(s) in {ROOT}/{f}."


def step_wait(W):
    rng = W.rng
    W.new_tag()
    return ("wait_for", {"target": f"ssh {HOST} '! pgrep -f \"tag {W.tag}\"'", "log": f"~/scratch/{W.tag}.log",
                         "max_seconds": 1200, "note": f"ab {W.tag} on {HOST}"}), \
        f"done after {rng.randint(200, 1100)} s\n" + _ab_report(rng, W, True)


STEPS = [(step_poll, 0.16), (step_inspect, 0.38), (step_grep, 0.08), (step_sed, 0.06), (step_git, 0.05),
         (step_bench, 0.07), (step_note, 0.01), (step_analysis, 0.03), (step_python, 0.04), (step_build, 0.04),
         (step_edit, 0.04), (step_wait, 0.02)]
POLL_AGAIN = 0.5


FOLLOW = {  # what a real agent tends to do next: write after a result, rebuild after an edit, fix after an error
    "done": [("step_inspect", 0.4), ("step_note", 0.1), ("step_git", 0.1)],
    "step_build": [("step_git", 0.4), ("step_bench", 0.3)],
    "step_edit": [("step_build", 0.5), ("step_edit", 0.2)],
    "step_wait": [("step_inspect", 0.4), ("step_note", 0.1), ("step_git", 0.1)],
    "error": [("step_python", 0.7)],
}


def next_step(W, prev):
    rng = W.rng
    key = "error" if W.error else ("done" if prev is step_poll and W.poll_cmd is None else (prev.__name__ if prev else ""))
    W.error = False
    x = rng.random()
    for name, w in FOLLOW.get(key, []):
        x -= w
        if x <= 0:
            return globals()[name]
    # polling comes in runs: after a poll, poll again while the job runs
    if prev is step_poll and W.poll_cmd and rng.random() < POLL_AGAIN:
        return step_poll
    if prev is step_grep and rng.random() < 0.4:
        return step_sed
    x = rng.random() * sum(w for _, w in STEPS)
    for fn, w in STEPS:
        x -= w
        if x <= 0:
            return fn
    return STEPS[-1][0]


TASKS = [
    "Lever {lever}: implement it on branch {branch}, measure it on {host} with bench/ab.py (--seeds 8 --rounds 4) "
    "against main, and report the verdict with the CI. Use worker checkout ~/{rdir} there.",
    "The round trace for {lever} looks off. Re-run it on {host} (~/{rdir}), compare the class shares with the last "
    "run, fix what is wrong, commit on {branch} and push.",
    "Keep the A/B campaign for {lever} going on {host}: build, run, poll until done, record the numbers, commit on "
    "{branch}. Checkout there: ~/{rdir}.",
]


def _msg_call(i, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}


def _size(m):
    return len(m.get("content") or "") + sum(len(c["function"]["arguments"]) + 40 for c in m.get("tool_calls", []))


def session(depth_tokens, turns, seed):
    """(prefix messages, [delta messages for turn 1..turns]) of one scripted session ~depth_tokens deep."""
    rng = random.Random(seed * 7919 + depth_tokens)
    W = World(rng)
    task = rng.choice(TASKS).format(lever=W.lever, branch=W.branch, host=HOST, rdir=W.rdir)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    chars = sum(_size(m) for m in msgs)
    prev, i, steps = None, 0, []
    total_steps_needed = None
    while True:
        fn = next_step(W, prev)
        (name, args), out = fn(W)
        # history tool results are capped like pi's truncation; most are small, some whole slices of source
        out = out[:rng.choice([1500, 3000, 6000, 12000, 20000])]
        call = _msg_call(i, name, args)
        res = {"role": "tool", "tool_call_id": f"call_{i}", "content": out}
        steps.append((call, res, fn))
        chars += _size(call) + _size(res)
        prev, i = fn, i + 1
        if total_steps_needed is None and chars >= depth_tokens * CHARS_PER_TOKEN:
            total_steps_needed = i + turns
        if total_steps_needed is not None and i >= total_steps_needed:
            break
        if rng.random() < 0.01:   # an occasional short user nudge, as in real sessions
            steps.append(({"role": "user", "content": rng.choice(["status?", "continue", "keep going, report when done"])},
                          None, None))
    prefix_steps, delta_steps = steps[:-turns], steps[-turns:]
    for call, res, _ in prefix_steps:
        msgs += [call] + ([res] if res else [])
    deltas = [[call] + ([res] if res else []) for call, res, _ in delta_steps]
    # measured turns get short tool results (the real new-message delta is ~20-600 tokens)
    for d in deltas:
        if len(d) > 1:
            d[1] = dict(d[1], content=d[1]["content"][:rng.choice([120, 300, 600, 1200, 1800])])
    return msgs, deltas


def requests(depth_tokens, turns, seed):
    """The open-loop request list of one session: messages for turn 1..turns (turn t = prefix + t deltas)."""
    msgs, deltas = session(depth_tokens, turns, seed)
    out, cur = [], list(msgs)
    for d in deltas:
        cur = cur + d
        out.append(list(cur))
    return out


SESSIONS_DIR = os.path.join(HERE, "agent2_sessions")


def frozen(n):
    """Frozen closed-loop history n (bench/agent2_gen.py): {"messages", "assistant": [{index, prompt_tokens}], "tools"}."""
    return json.loads(gzip.open(os.path.join(SESSIONS_DIR, f"s{n}.json.gz")).read())


def frozen_requests(n, depth_tokens, turns):
    """Open-loop requests at the first `turns` assistant points of history n whose prompt is >= depth_tokens:
    each prompt is the history up to (not including) the model's own reply there."""
    d = frozen(n)
    pts = [a for a in d["assistant"] if a["prompt_tokens"] >= depth_tokens][:turns]
    return [d["messages"][:a["index"]] for a in pts], d["tools"]


def frozen_sessions():
    return sorted(int(f[1:-8]) for f in os.listdir(SESSIONS_DIR) if f.startswith("s") and f.endswith(".json.gz"))


def export(outdir, sessions, turns):
    os.makedirs(outdir, exist_ok=True)
    ids = frozen_sessions()
    for k in range(sessions):
        n, depth = ids[k % len(ids)], DEPTHS[k % len(DEPTHS)]
        reqs, tools = frozen_requests(n, depth, turns)
        with open(os.path.join(outdir, f"session{k}.jsonl"), "w") as f:
            for m in reqs:
                f.write(json.dumps({"messages": m, "tools": tools}) + "\n")
        print(f"session{k}: history s{n}, depth >= {depth} tokens, {len(reqs)} turns")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("outdir")
        ap.add_argument("--sessions", type=int, default=3); ap.add_argument("--turns", type=int, default=TURNS)
        a = ap.parse_args()
        export(a.outdir, a.sessions, a.turns)
    elif len(sys.argv) >= 2 and sys.argv[1] == "stats":
        from collections import Counter
        msgs, deltas = session(DEPTHS[1], TURNS, 1)
        c = Counter(m["tool_calls"][0]["function"]["name"] for m in msgs if m.get("tool_calls"))
        print(len(msgs), "messages", sum(_size(m) for m in msgs) / CHARS_PER_TOKEN, "est tokens", dict(c))
        print("delta chars", [sum(_size(m) for m in d) for d in deltas])
    else:
        print(__doc__)
