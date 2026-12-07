#!/usr/bin/env python3
"""real_agent2: a SYNTHETIC agent workload with the shape of the user's real Fast Friend turns.

Why: real_agent (bench.py) writes 72 % XML structure tokens; real turns write 14 % (PROGRESS.md, "round trace
of real tool-call turns"), so every draft lever was sized on the wrong shape. Shape targets come from aggregates of
the recorded turns only (tools/real_shape.py, and the real-turn round trace): bash 94 % of calls, output median
~110-160 tokens, prompt 60-180K, new-message delta ~20-600 tokens, 0-12 % thinking; first rejection by class
none 43 / free argument 23 / copy 20-25 / XML 6.5 % of rounds, 3.94-4.07 tokens per round.

Design (measured: scripted histories make the model copy the script, 0.3-1.4 % free-argument tokens whatever the
templates): the histories in bench/agent2_sessions/ were WRITTEN BY THE MODEL ITSELF, closed loop, in a simulated
repository (bench/agent2_gen.py: grep/sed/cat on a frozen snapshot of this repo's source, job logs that progress,
GPU state, git; a scripted user opens a new topic every 4-10 turns). They are frozen, so every machine replays the
same prompts. The workload replays them open loop at depth like the real replay: each request is the history up to
the model's next reply. All content is synthetic; nothing private.

  bench/agent2.py export OUTDIR [--sessions 3] [--turns 16]   session*.jsonl for bench/real_round_trace.py run
  PICKLE_REAL_AGENT2=1 bench/bench.py SERVE TAG                headline decode / turn wall (bench.py)
  bench/ab-real.py --workload agent2 --seeds 8 --rounds 4 ...  paired A/B on this workload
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


TASKS = [
    "Lever {lever}: implement it on branch {branch}, measure it on {host} with bench/ab.py (--seeds 8 --rounds 4) "
    "against main, and report the verdict with the CI. Use worker checkout ~/{rdir} there.",
    "The round trace for {lever} looks off. Re-run it on {host} (~/{rdir}), compare the class shares with the last "
    "run, fix what is wrong, commit on {branch} and push.",
    "Keep the A/B campaign for {lever} going on {host}: build, run, poll until done, record the numbers, commit on "
    "{branch}. Checkout there: ~/{rdir}.",
]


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
    else:
        print(__doc__)
