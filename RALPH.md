# Goal: PickleEngine, research-driven improvement loop (runs until the user stops it)

PickleEngine (this repo, started from qwengine) must become the fastest Qwen4-35B-A3B engine on the RTX 5090
on EVERY metric at once: SVG >= 1278, code gen >= 1034, chat >= 501, prose >= 413, prefill >= 17447 tok/s,
while keeping quality (QA >= 19/20, code >= 4/5) and greedy output correctness. Targets: docs/RESEARCH.md.
The greedy bench is the GUARDRAIL, not the prize: the user feels decode under Fast Friend's real settings
(sampling + thinking, ~600-730 tok/s, not the greedy 1028), and the desktop "misses" are mostly quickshell
noise. Primary target = real-settings decode; keep a change only if it improves that with no greedy metric >3% worse.

Each iteration:
1. Read docs/NIGHT-ROADMAP.md FIRST (the night's build+test order and keep/drop rules), then docs/RESOURCES.md
   (the engine's map of its TWO computers — how to use each independently), then docs/RESEARCH-WATCH.md
   (the research frontier: pending advances the loop tests and tries to implement), then
   docs/LIVING-ARCHITECTURE.md (the living-engine convention: state identity, action ladder r0–r6, gates),
   then docs/RESEARCH.md, PROGRESS.md and results/best.json. Follow the roadmap's order.
   **Research-watch rule:** a pending-queue item in RESEARCH-WATCH.md is always a candidate lever; when that
   queue is empty, do a research scan first (web-search the sources listed there for a new inference-engine
   advance), append it to the ledger with a verdict, and add its lever. Pick ONE concrete
   hypothesis for the weakest metric
   (the greedy bench is essentially met - aidator SVG 1273/1278, codegen over target; the desktop misses are
   mostly quickshell noise. Aim at decode under sampling+thinking, the way Fast Friend actually runs; the greedy
   bench is the guardrail). Research it: read the relevant code in this repo and in the reference engines
   (Basalt ~/Work/basalt-test/src, Strata and llama.cpp checkouts in ~/Work/engine-refs), then hand the
   work to your Opus 5.5 workers (`opus-worker` agents, up to 5 in parallel). The user has plenty of Claude tokens
   and wants them used (2026-12-06): no limit on worker calls, and several levers may be worked on at once,
   one per worker and branch, as long as each is measured and judged on its own.
2. Implement it on a git branch. Keep changes small and correct.
3. Measure with `bench/pickle-bench <short-tag>` (bash timeout 2400 s). It builds and benchmarks on aidator, the second
   RTX 5090 (ssh aidator1), and compares with results/best-aidator.json; if aidator is unreachable it runs here and
   compares with results/best.json. Compare numbers only within one machine.
4. Keep it only if quality holds and the target metric improves without making another metric >3% worse:
   merge to main, update that machine's best file (copy the new numbers), commit, `git push`, then run
   `tools/pickle-release` so the RUNNING engine (Fast Friend on :8090, served from ~/Work/pickle-engine-release)
   updates to the new main, rebuilds and restarts — **the engine updates itself** and continues on the improved
   build. Otherwise drop the branch.
5. Append to PROGRESS.md: hypothesis, change, numbers before/after, kept or dropped, and the next idea.
   Also record the lever's **action-ladder rung** (r0–r6, from docs/LIVING-ARCHITECTURE.md §8) and the
   **pickle-identity** before/after (`tools/pickle-identity`), plus the **gate** results (KL/argmax/PPL/termination)
   once the gate lands. Also add durable findings to docs/RESEARCH.md.

Second track (user request 2026-12-06): context beyond 256K. Read "Context beyond 256K" in docs/RESEARCH.md
first; tools are in tools/ramkv/. Work it in this order, one hypothesis per iteration like the main track:
(a) make block scoring/selection in indexer.cu faster and exact at depth (it costs +10% step time at 250K and
+39% at 500K; this also speeds up today's long sessions, so it counts for the primary target). Measure with
`qwengine-profile --ctx 524288 --kv4 --pos <60000|250000|500000>`; keep only if selections stay bit-identical
(compare QW_SEL_DUMP output before/after) and no greedy metric gets >3% worse.
(b) then the RAM tier for old KV (design in RESEARCH.md), behind a flag, default off until it is bit-exact against
the all-VRAM path at 250K and costs < 2% per step. (c) then a real-text quality check past 256K (plant facts
early in a 400K+ prompt and ask for them). Alternate with the main track; do not drop the main track for this.

**Two machines, both full test machines (changed 2026-12-06 by the user).** The loop's brain is now Claude
(Fable 5.2 orchestrator + up to 5 Opus 5.5 `opus-worker` agents), so it no longer lives on this computer's GPU.
Both RTX 5090s are yours for tests, all the time, in parallel:
- **aidator** (`ssh aidator1`): the clean lab. `bench/pickle-bench <tag>` builds and benchmarks there and compares
  with `results/best-aidator.json`; `bench/on-aidator '<cmd>'` runs any GPU program there (`--file x.cu` copies a
  scratch file to ~/scratch/ first).
- **desktop** (this computer, LACT-overclocked, shares the card with quickshell): a second lab AND the real-hardware
  validator. `PICKLE_HOST= bench/pickle-bench <tag>` benchmarks here and compares with `results/best.json`; it stops
  the live server on :8090, takes the GPU lock and restarts the server itself. For other GPU programs here (A/B of a
  second candidate, profilers, test kernels) stop the server with `PICKLE_BENCH=1 basalt-serve stop`, run under
  `flock $HOME/.pickle-gpu.lock`, and start it again with `basalt-serve start` when the job ends.
Rules: one GPU job per machine at a time (the lock); keep BOTH GPUs busy, e.g. two different candidates at once, or
the same candidate on both to confirm it. Compare numbers only within one machine. A lever is kept when it wins on
aidator and the desktop confirms it (> 5 %, same sign); then merge to `main`, update that machine's best file
(per-metric best, never a whole-file replacement that lowers a metric), commit, push, `tools/pickle-release`.
The server on :8090 is the brain of Fast Friend and the user's local agents by DAY. During the night run (until
07:30) nobody uses it, so it may stay DOWN between desktop tests: do not restart it after every job (each restart
costs a model load and blocks the next test). Stop it with `PICKLE_BENCH=1 basalt-serve stop`, but only when its log
(~/.cache/basalt-serve.log) shows no request in the last 2 minutes. From 07:30 it must be up on the released build
(`basalt-serve start`), and stay up.
MEASURED COST OF RESTARTS (2026-12-07, 6,139 recorded turns): 81 of the 116 real cache misses were a freshly
started server, about 18 % of ALL the time the user waited on Fast Friend; each one re-prefills ~140K tokens. So by
DAY (07:30-23:00, or whenever a request reached the server in the last 10 minutes) never stop or restart :8090 for a
bench: bench on aidator. Desktop GPU tests are night work. A release restart (`tools/pickle-release`) is the one
allowed daytime restart; batch releases instead of doing one per lever.
`bench/desktop-night.sh` (the old Track B) is stopped; the orchestrator schedules the desktop itself. The engine is
ALWAYS EVOLVING against the user's metrics (SVG ≥ 1278, codegen ≥ 1034, chat ≥ 501, prose ≥ 413, prefill ≥ 17447;
QA ≥ 19/20, code ≥ 4/5; primary = real-settings decode) — find a win, confirm it on real hardware, merge, serve,
measure, repeat.

**Workers must outlive nothing (learned 2026-12-07, iteration 29 died of this).** The iteration runs as
`claude -p`: when the orchestrator's turn ends, every background agent and background shell is killed 10 minutes
later. So start workers in the FOREGROUND (`run_in_background: false`; several Agent calls in one message still run
in parallel) and never end the turn while a worker or a GPU job of yours is running. A worker must commit its work
on its branch at every milestone, so a killed worker loses minutes, not its whole job.

**How the work is split (the user's order 2026-12-06 23:10).** Build and research run side by side, never one
waiting for the other:
- BUILD/TEST workers (most of them, and both GPUs): take the top items of the pending queue in
  docs/RESEARCH-WATCH.md (plus docs/ITER23-NEXT.md), one item per worker and branch: implement, build, measure
  on aidator, confirm on the desktop. Earlier iterations already researched these; do not re-research them.
- RESEARCH worker(s) (at most one or two, no GPU): scan for new advances and analyse our own results; they do
  NOT interrupt the builders. Everything they find goes to the END of the pending queue in RESEARCH-WATCH.md
  (source, the idea, expected gain, how to test it), and the builders pick it up when they reach it.
- The orchestrator keeps the queue ordered (a benchmark finding may jump the queue), judges every result and
  refills idle workers at once. A GPU with no job while the queue is non-empty is a planning error.

**Short tests only (the user's order 2026-12-06 23:15).** No single test longer than 20 minutes; run more short
ones instead. One `bench/pickle-bench` run takes about a minute once built, so repeat it (5-10 runs per side) rather
than lengthen it. `bench/ab-real.py`: use the short setting (`--seeds 8 --rounds 4`, ~7 min) by default and at most
`--rounds 2` (~17 min). Long-context checks run with a hard `timeout 1200` and a scaled-down prompt first; a test
that hits 20 minutes is killed by its own timeout and recorded as a finding, never left running.

Context is limited: early in the iteration append '## Iteration N (in progress)' with your hypothesis to PROGRESS.md,
and update it after each milestone (commit hashes, numbers), so nothing is lost if the session ends. Read big files in
parts or let a deepseek_agent read them and report only what matters.

Never write RALPH: DONE. The user stops the loop with `touch .ralph/stop`.

## USER DECISION 2026-12-07 ~07:01: exactness outranks speed

The user decided, after reading the night's findings: "the two exactness errors must be fixed". This overrides the
keep rule for these two items: a measured speed loss is accepted as the price, but keep it as small as it can be made.
1. Greedy: the served greedy path must return the true argmax of the full-vocabulary head at every position, at
   every verify width, on a fresh server and on the Nth request (today the screened head misses 0.73 % of positions).
   Base: branch sup-greedy-width (PICKLE_GREEDY_EXACT, PICKLE_QSA_FIXED_SPLITS). The bound must be proven, not
   empirical. Greedy metrics and the gate reference are re-baselined once, in the same change, with the old and the
   new numbers both written to PROGRESS.md.
2. Sampling (the user's real turns): the sampled token must be distributed as the model's distribution under the
   request's sampling settings. Two causes to remove: the verify width chosen from the drawn drafts' own confidence
   (base: branch sup-sampling-exact, PICKLE_SAMPLED_CONF), and the screened lm_head used when sampling (up to 0.12
   total variation). bench/sampling_exact.py is the acceptance test and becomes part of the gate.
Until both are default-on in the released build, nothing describes the engine's output as exact. No other lever
is released ahead of these two.

### Correction by the user, 2026-12-07 ~07:03: exact AND as fast

The user does NOT accept a speed loss as the price: "I want the speed gains but solve the problems". So the two
exactness items above are done only when the output is exact AND the speed metrics are not below tonight's main
(within the measured noise floor), on the greedy bench and on the real-turn measures. A fix that is exact but slower
is an intermediate step, kept behind its switch, not a result: keep working on its cost (sound but tighter bounds so
the rescore fires rarely, a width signal independent of the drawn tokens that keeps the adaptive width's yield,
cheaper exact head kernels), and pay any remaining cost back with speed found elsewhere before the default flips.
Report both numbers together every time: exactness evidence and speed against tonight's main.
