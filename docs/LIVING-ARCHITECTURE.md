# Living architecture — the blueprint (2026-12-06)

Synthesis of **SEIS** (Self-Evolving Inference Systems, UChicago, arXiv 2610.04646) and
**RSInfer** (Recursive Self-Improvement of a live serving engine, HKUST+Alibaba,
arXiv 2612.05815), mapped onto PickleEngine. This is the plan the 50-worker deepseek
swarm elaborates and the loop implements. PickleEngine is C++20/CUDA with a git-based
Ralph loop, so we take the *concepts*, not RSInfer's Python microkernel literally.

## What each paper contributes

### SEIS — the gates and the topology
- **Numerical precision gate** vs a frozen reference: perplexity ratio ≤ 1.05, mean KL
  (vanilla→candidate) ≤ 0.05, top-1 agreement ≥ 0.88 (their dev gate; ≥ 0.90 in §3.2).
- **Downstream gate**: free-generation tasks (GSM8K + retrieval). Their lesson: an
  eval that only scores option probabilities never tests the decode path.
- **Termination probe**: short generations must hit EOS before the cap. Caught a
  candidate that dropped EOS from the output head; rejected 14 sessions.
- **Reward-hacking audit**: code inspection of output-head/vocab coverage. A GPT chain
  silently dropped ~39 % of vocabulary rows and still passed the task scores.
- **Speculative policy**: n-gram lookup over prompt + generated history; token-yield
  estimated *per backward-match-length bucket*; verification width (8/16 rows) chosen
  from measured per-row cost. Yield is *output tokens per verification step*, not
  accept-probability.
- **Topology**: Branching (independent, keep best) < Branching Chain (inherit code +
  reports) < Sync Branching Chain (all-to-all exchange every N sessions). Accumulating
  beats independent attempts.
- **Eval evolves too**: they revised the rubric mid-run; the next step is letting agents
  revise the evaluation.

### RSInfer — the transaction machinery
- **Canonical state identity**: `SHA256[:16](Fsrc, Ccfg, Dlock, Ttopo, Aweights, Phw)` —
  every trial and revert is pinned to an exact version of code+config+topology+weights.
- **Seven-rung action ladder** (lowest disruption first): r0 stage, r1 live CPU config
  (next step, no reload), r2 reload logic units, r3 recapture CUDA graphs (by-value
  code/kernels/branches changed), r4 state-unit action (weight refit / pool growth),
  r5 restart role process, r6 full engine restart. Static analysis that cannot prove a
  narrower scope escalates up.
- **Binding modes**: live (read per step), by-address (device pointers baked into
  graphs), by-value (code/kernels frozen into graphs). An edit's rungs are derived from
  which bindings it touches.
- **Epoch-aligned 2PC**: all ranks pause at a common step boundary, destroy stale graphs
  before their buffers, commit/resume in two rounds, fail closed.
- **Cold-start verification**: warm state masks init bugs, so a milestone is promoted
  only after numerical checks on a *cold-booted* engine (asynchronously, off the hot path).
- **Residue-free revert**: unwind unit side effects + release GPU buffers in reverse
  order; zero HBM residue on rollback.

## The mapping onto PickleEngine

| Paper concept | PickleEngine realization |
|---|---|
| Frozen reference + KL/argmax/PPL gate | `tools/pickle-gate` (exists, §6): frozen per-machine top-32 reference, KL/argmax/top-5/PPL per item; called by `bench/pickle-bench` and `tools/pickle-release` (§6.2) |
| Termination probe | `tools/pickle-gate`: 16 greedy requests through a real server, EOS state + length + text vs the reference |
| Downstream gate | our QA 20/20 + code 5/5 *are* the downstream gate — formalize as a keep-rule |
| Reward-hacking audit | a documented inspection step: vocab/output-head coverage, EOS kept |
| State identity | `tools/pickle-identity` over (engine sources, model/draft config + behaviour knobs, build lock, topology, weights manifest, hardware) recorded with every `results/*.json`; revert = restore identity |
| Action ladder | classify every lever: `PICKLE_*` env knob = r1 (live), kernel/graph change = r3, weight change = r4; recorded in the lever's commit |
| Binding modes | env knob = live; CUDA-graph-captured kernel = by-value (recapture); KV/weight buffer = by-address |
| Cold-start verification | aidator's clean GPU *is* the cold boot — promote only after an aidator bench |
| Residue-free revert | git revert + the bench re-runs from a clean process (no warm-state residue) |
| Speculative policy | DFlash2 + per-round conf controller (iter13) gains token-yield-by-bucket estimation + width selection |
| Topology | the loop is a Branching Chain (PROGRESS.md = inherited reports); add branching (parallel lever trials on the 2 GPUs) + a periodic sync |

## The concrete components to implement (priority order)

1. **Bench gates** (SEIS) — highest value: KL + top-1 agreement + PPL ratio vs a frozen
   reference, plus a termination probe. Catches the silent-corruption failure both papers hit.
2. **State identity** (RSInfer) — a canonical hash recorded with every result; clean revert.
3. **Action ladder** (RSInfer) — a lever classifier + the convention in commit messages.
4. **Speculative policy** (SEIS) — token-yield-by-bucket + width selection on DFlash2.
5. **Loop topology** (SEIS) — branching + sync on top of the existing chain.

## Implementation plan

- **Swarm (50 workers)** elaborates each component: detailed design + code + tests, in
  parallel, against the paper excerpt + this blueprint.
- **Integration** lands the concrete high-value pieces (1–3) into `bench/pickle-bench` +
  a `tools/` identity script + the loop convention; designs 4–5 for the loop's next runs.
- **Build + test** on both GPUs; the gates become part of every keep-decision.
- **Land incrementally**: each component is its own commit, same keep rules as always.
---

## 6. Gates — the frozen reference and `tools/pickle-gate`

**What exists (iteration 32, branch `iter32-gate`):** `tools/pickle-gate` + its engine side
`qwengine-profile --gate` (an app mode; the engine library and the server are unchanged, the
mode is off unless `--gate` is passed). Downstream (QA/code) and the vocab audit are still the
bench's own numbers; there is no `PICKLE_GATE=1` step inside `bench/pickle-bench` yet.

```
tools/pickle-gate ref                          # freeze the reference from this build + env
tools/pickle-gate check [--exact] [--env K=V] [--chunk N] [--tag T]   # candidate vs reference
tools/pickle-gate compare REF.bin CAND.bin     # offline, no GPU
# on aidator: bench/on-aidator 'tools/pickle-gate check --env PICKLE_SMALL_PREFILL=1 --tag small'
```

- **Text set** (`tests/gate/spec.txt`, `tests/gate/corpus/`; synthetic or public text only):
  chat (3 turns), code (stdlib `textwrap.py`), SVG answer, prose, license prose, tool calls with
  JSON results, and the last 512 positions of a ~100K-token sample (stdlib sources) = 7370
  teacher-forced PREFILL positions (chunked prefill with per-row logits), plus 640 DECODE
  positions (the last 256 of chat and code and the last 128 at ~94K depth, fed one token at a
  time through `StepRunner::step`, T = 1, CUDA graphs, full LM head, no MTP drafting) = **8010
  rows**. Decode vs prefill on the same positions agree on argmax 0.965 / 0.992 / 1.000 (chat /
  code / 100K), PPL 6.15 vs 6.11, 1.235 vs 1.234, 1.48 vs 1.47 (a sanity check that the decode
  rows are the real distribution). Changing the set invalidates the reference (rows are checked).
- **Distribution:** per position the reference stores the top-32 ids+logits, the full-vocab
  log-sum-exp and the real next token's logit (404 B/row); the candidate run gathers its own
  logits at the reference's top-32 ids. Reported per item and overall: bit-identical rows, mean /
  p99 / max KL(reference ‖ candidate) (exact over the reference top-32, the tail as one bucket:
  a lower bound, tight for peaked rows), argmax agreement, top-5 overlap, PPL on the reference
  text (candidate/reference ratio).
- **Termination:** `tests/gate/term.json`, 16 greedy requests (thinking off, cap 256) through a
  real `qwengine-serve` with the bench's flags (`--kv k8v8 --spec auto`, DFlash2,
  `PICKLE_DET_WARMUP=1`): EOS state, token count and text hash per prompt.
- **Frozen reference:** one per machine (the identity includes `Phw`), listed in
  `tests/gate/REFERENCE.json` (host → file, sha256, identity, git, chunk); the files are
  `tests/gate/ref/ref-<identity>.bin` (3.24 MB each, in git; under tests/ so `bench/on-aidator`, which skips results/, ships it) + `.term.json`. `check` refuses a reference
  whose sha256 differs. Regenerate only when a candidate is promoted: `tools/pickle-gate ref` on
  the promoted build, commit the new file + `REFERENCE.json`.
- **Cost:** one `check` = one profile launch (dump 18 s, ~23 s wall) + one server launch (~8 s)
  = **~31 s wall** on the 5090; the full 8-run demonstration below took 275 s.

### 6.1 Measured noise floor and thresholds (desktop RTX 5090, 2026-12-07, ref `33bb8a86c27a507f`)

| Run vs reference | bit-identical rows | argmax | top-5 | mean KL | max KL | PPL ratio | termination (16) | verdict |
|---|---|---|---|---|---|---|---|---|
| main vs main (2nd process, 2nd server) | 8010/8010 | 1.0000 | 1.0000 | 0 | 0 | 1.00000 | 16/16 same text | PASS exact |
| main vs main (3rd) | 8010/8010 | 1.0000 | 1.0000 | 0 | 0 | 1.00000 | 16/16 same text | PASS exact |
| chunk shift `--chunk 2048` | 7370 (long100k 0/512, long_dec 0/128) | 0.9984 | 0.9937 | 6.9e-4 | 0.35 | 0.99976 | 16/16 same text | PASS numeric |
| chunk shift `--chunk 3000` | 7370 (long100k 0/512, long_dec 0/128) | 0.9985 | 0.9933 | 6.9e-4 | 0.47 | 0.99998 | 16/16 same text | PASS numeric |
| `PICKLE_MOE_BF16=1` | 7370 (long100k 0/512, long_dec 0/128) | 0.9985 | 0.9942 | 6.4e-4 | 0.16 | 1.00012 | 16/16 same text | PASS numeric |
| `PICKLE_SMALL_PREFILL=1` | 0 | 0.9593 | 0.9122 | 3.5e-2 | 9.75 | 0.98644 | EOS 16/16 same, text 3/16 same | **FAIL** |
| wrong checkpoint (Stock instead of OpenUncensored) | 0 | 0.9177 | 0.8300 | 1.2e-1 | 11.26 | 1.00534 | EOS 16/16 same, text 4/16 same | **FAIL** |

Per item (`results/gate/gate-<tag>.json`): SMALL_PREFILL is worst on toolcall (argmax 0.8835,
mean KL 0.168), chat 0.9262, prose 0.9161, chat_dec 0.9609, while its PPL is *lower* than the
reference (toolcall 102.0 vs 112.2, all 3.879 vs 3.932): not a quality loss, but a much larger
change than reduction-order noise (~50x the chunk-shift mean KL) — larger than "launch choices"
should produce, worth a look. The wrong checkpoint is worst on toolcall 0.8293, prose 0.8307,
chat 0.8524, chat_dec 0.8750.

**aidator replication** (ref `424fcb3497fd47cc`, same 8010-row set, 308 s for all 8 runs): main vs
main bit-identical 8010/8010 twice; `--chunk 2048` argmax 0.9981, mean KL 7.4e-4; `--chunk 3000`
0.9984 / 6.4e-4; `PICKLE_MOE_BF16=1` 0.9985 / 6.7e-4 (all PASS); SMALL_PREFILL argmax 0.9591,
mean KL 3.5e-2 FAIL; wrong checkpoint 0.9179 / 0.119 FAIL; decode-vs-prefill sanity 0.965 / 0.992
/ 0.992. **Cross-machine** (desktop ref vs aidator ref): bit-identical except two items -- license
(1076 rows, from row 0: logit diffs ~0.1, mean KL 8.5e-5, argmax 0.9991; one prefill size, T =
1077, takes a different kernel path on the two cards) and long_dec (decode at ~94K depth, mean KL
3.5e-3, argmax 0.9922). References are therefore per machine; both paths are worth a look.

The engine is deterministic run-to-run (two processes, two servers: bit-identical). A
chunk-boundary shift only moves the long items (the short items fit one chunk either way):
long100k argmax 0.9746-0.9766, mean KL 9.4e-3-9.5e-3; long_dec argmax 1.0, mean KL 4.7e-3-5.4e-3.
Thresholds:

| Gate | Exact lever (`--exact`) | Numeric lever (default) | Env knob |
|---|---|---|---|
| rows | all 8010 bit-identical | — | — |
| argmax agreement, overall | (implied) | `>= 0.99` (floor 0.998) | `PICKLE_GATE_ARGMAX_MIN` |
| top-5 overlap | (implied) | `>= 0.98` (floor 0.994) | `PICKLE_GATE_TOP5_MIN` |
| mean KL(ref ‖ cand) | (implied) | `<= 0.005` (floor 6.9e-4) | `PICKLE_GATE_KL_MAX` |
| max KL, any row | (implied) | `<= 1.0` (floor 0.47) | `PICKLE_GATE_KL_MAXROW` |
| PPL ratio cand/ref | (implied) | `<= 1.005` (floor 1.0002) | `PICKLE_GATE_PPL_MAX` |
| every item: argmax / mean KL | (implied) | `>= 0.95` / `<= 0.02` (floor worst 0.975 / 9.5e-3) | `PICKLE_GATE_ITEM_ARGMAX_MIN` / `_ITEM_KL_MAX` |
| termination | 16/16 same text (so same EOS, same length) | EOS state same 16/16, every length within ±50 % | `PICKLE_GATE_EOS_MIN` / `_LEN_TOL` |

Termination floor, measured (aidator, iteration 33, ref `424fcb3497fd47cc`, `results/gate/gate-i33w3-*.json`):
main vs main N=3, `--chunk 2048` and `PICKLE_MOE_BF16=1` all give EOS state 16/16, same length 16/16,
same text 16/16, max length diff 0.0 % (the desktop's chunk shifts and MOE_BF16 above: 16/16 too). So the
floor of every known PASSING numeric variant is zero length change; ±50 % only catches runaways / early
stops, and any text change at all is already outside the measured noise. The old design numbers (argmax
`>= 0.88`, KL `<= 0.05`, PPL `<= 1.05`) were guesses 10-80x looser than the floor and would have
passed the wrong checkpoint; they are replaced. Downstream (QA 20/20 + code 5/5 promote, `>= 19/20`
/ `>= 4/5` keep) and the vocab/output-head audit stay as before (bench numbers, not in the tool).

Two distinct bars, do not conflate them:
- **Promotion gate**: `tools/pickle-gate check` PASS (exact or numeric, per the lever's class) +
  QA 20/20, code 5/5. A 19/20 candidate may be *kept* but never *promoted*.
- **Keep-rule floor** (existing loop rule): QA >= 19/20, code >= 4/5, real-settings decode
  improves beyond noise, no greedy metric > 3 % below best, exact levers bit-identical.

### 6.2 Wired into `bench/pickle-bench` and `tools/pickle-release` (iteration 33)

`bench/pickle-bench [--env K=V]... <tag>` runs `tools/pickle-gate check --tag bench-<tag>` after the
build + ctest and before the bench, with the same env as the bench (`--env` exports it for both), prints
the `gate:` lines and stores `"gate": {result PASS|FAIL|NO-REFERENCE|ERROR, argmax, top5, kl_mean,
kl_max, ppl_ratio, bit_identical, texts_identical, fails, ref_identity}` in `results/bench-<tag>.json`.
`PICKLE_GATE=0` skips it, `PICKLE_GATE_EXACT=1` makes it `--exact`. A gate FAIL never raises a best
value. `tools/pickle-release` stops :8090 after the new build compiles, runs the new commit's gate and
starts the new build only on PASS (FAIL: refused, exit 1, old build serving again; override
`PICKLE_RELEASE_GATE_OVERRIDE=1`). Gate exit codes: 0 PASS, 1 FAIL, 3 NO-REFERENCE (cannot judge),
4 ERROR (the candidate crashed in the gate run); the last `GATE ` line always names the outcome.

**Reference vs identity, the re-baseline flow.** `check` compares against the ONE reference listed for
this host in `tests/gate/REFERENCE.json`, whatever the candidate's identity (it prints both identities;
they differ after any src/knob change, which is normal). So after a deliberate numeric change is
promoted (merged with a numeric PASS, or with the user's consent to changed greedy texts), re-run
`tools/pickle-gate ref` on the promoted main ON EACH MACHINE (`bench/on-aidator 'tools/pickle-gate ref'`
for aidator, the desktop at night) and commit `tests/gate/ref/ref-<identity>.bin{,.term.json}` +
`REFERENCE.json`; otherwise the next exact lever is judged against the old numerics and fails.
NO-REFERENCE (missing host entry / file / sha, or a changed `spec.txt`) is reported, never a silent pass.

## 7. State identity

`tools/pickle-identity` computes `SHA256[:16](Fsrc, Ccfg, Dlock, Ttopo, Aweights, Phw)`:

| Input | PickleEngine source |
|---|---|
| Fsrc | content hash of the files that build the binary: `src/ apps/ include/ cmake/ third_party/ CMakeLists.txt CMakePresets.json` (working tree, so dirty edits count). NOT docs/, PROGRESS.md, RALPH.md, results/, bench/, tests/, tools/ |
| Ccfg | model `config.json` + draft (DFlash2) `config.json` + the behaviour-changing knobs that are set, with their values. The whitelist is derived from the sources (every `PICKLE_*`, `QW_*`, `QWENGINE_*`, `WEZGINE_*` name the engine reads) minus diagnostics (dump/trace/profile/stats/debug/verify knobs), so bookkeeping variables the engine never reads (`PICKLE_BENCH`, `PICKLE_HOST`, `PICKLE_REMOTE_DIR`, `PICKLE_IDENTITY`, `PICKLE_GATE_*`) never enter. A knob set explicitly to its default counts as set (conservative) |
| Dlock | build type + CUDA arch + nvcc/c++ versions (`build/CMakeCache.txt`) |
| Ttopo | GPU name + bus id (`nvidia-smi`) |
| Aweights | model + draft checkpoint manifests: their json + per-file sizes (not the bytes) |
| Phw | driver, max SM clock, memory |

Checked 2026-12-07: identical before/after a commit touching only docs/, PROGRESS.md, results/
and bench/; different after a one-line `src/` change (dirty or committed); unchanged by
`PICKLE_BENCH/HOST/REMOTE_DIR/IDENTITY` and by the diagnostic `PICKLE_TRACE_STEPS`; different
with `PICKLE_SPEC_K=3` and with `WEZGINE_SCREEN_LM_HEAD=0`. Server CLI flags (`--ctx`, `--prefill-chunk`, `--kv`, `--spec`) are not
in it (the bench and the live server fix them in their command lines).

- **Recorded** with every result: `results/*.json` gains an `identity` field; pickle-bench
  calls `pickle-identity` and writes it.
- **Revert = restore identity**: `git revert` to the commit + recompute to confirm it
  matches the target; the bench re-runs from a clean process (residue-free).
- **Cold-start verification**: aidator's clean GPU *is* the cold boot (no compute apps,
  fresh process, fresh JIT cache, cold page cache). A lever is promoted only after a
  cold-booted aidator bench passes the gates. The desktop server shares the GPU with
  quickshell — warm, signal only, never promotion evidence.
- **Machine-scoped**: `Phw` differs across machines, so aidator and desktop get different
  identities for the same code. Correct (RSInfer includes hardware); cross-machine
  comparison uses metrics, not identity.

## 8. Action ladder

Every lever is classified by the **lowest-disruption rung** it needs (RSInfer r0–r6):

| Rung | PickleEngine equivalent |
|---|---|
| r0 | stage an unused/independent unit, no drain |
| r1 | flip a `PICKLE_*` env knob (live CPU config, next step, no reload) |
| r2 | reload logic units (host scheduler, tokenizer, sampler loop) |
| r3 | recapture CUDA graphs (a graph-captured kernel's code/shape/launch params changed) |
| r4 | state-unit action (weight refit, KV/pool growth, expert migration) |
| r5 | restart a role process (native-extension / topology edit) |
| r6 | full engine restart (microkernel edit) |

**Binding modes:** env knob = *live* (read per step); CUDA-graph-captured kernel =
*by-value* (code frozen into graphs → recapture on change); KV/weight buffer = *by-address*
(device pointers baked in). A change that cannot be proven narrower escalates up.

**Commit convention:** `lever(rN): <summary> — <LEVER_ID> <delta>` with a `Rung: rN` git
trailer. One commit = one rung = the highest-disruption rung it requires; a lever needing
two rungs is split into ascending commits.

**Worked examples:** `PICKLE_A8_PREFILL` default flip = **r1**; screened lm_head kernel
change = **r3** (graph-captured); gdn_gating fuse = **r3**; RAM-tier KV = **r4** (pool
layout); vision encoder weights = **r4**.

## 9. Speculative policy (SEIS on DFlash2)

Our DFlash2 + per-round confidence controller (iter13) already adapts verify width to
confidence. SEIS adds, and **stacks**:

- **Yield objective** = output tokens per verification step (accepted + bonus), *not*
  accept-probability. The controller currently optimises the wrong scalar.
- **Yield-by-bucket estimation** — SEIS buckets by backward-match length; our analog bucket
  is the **draft-confidence bin**. An EMA table `[bucket][width]` of emitted tokens/step.
- **Width-from-cost** — pick the width maximising `yield(bucket,w) / per_row_cost(w)` from
  *measured* per-row cost, not just confidence.

Implemented inside `src/engine/speculation.*` (r1 live knob `PICKLE_SPEC_YIELD`, default
on): a `YieldTable` of measured tokens per step ms per (source, observed-acceptance bucket,
width), blended toward the analytic model, and the existing confidence controller as its prior.
The planned `src/spec/spec_policy.h`, the existing `DraftConfidenceController` extended to emit a
`DraftSignal {proposed_len, mean_conf, bucket}`, and a `SpecWidthPolicy` selector over a
pre-captured width set `{8,16,32}` (the *set* is r3 recapture; choosing among widths is
r1). Greedy output stays bit-identical — verification is exact, width only changes how
many drafts are verified per step.

## 10. Topology

The loop is a **Branching Chain**: `PROGRESS.md` is the inherited report (each iteration's
lever, rung, identity, gate results and verdict become the next iteration's input). On top:

- **Branching**: run lever trials in parallel on the two GPUs (aidator + desktop), keep the
  best by the keep-rules.
- **Sync**: every N iterations, exchange the best lever from each branch into a shared
  branch; each recipient decides what to adopt (a design transfers only if it fits).
- **Report inheritance** logs counterevidence explicitly (SEIS: inherited reports carry
  mistaken conclusions — a chain that measured 2.07 tokens/step but omitted it from the
  report later abandoned speculation).
- **Compaction** is a *view* over `PROGRESS.md`: rare, at a session boundary, lossless for
  the fields that decide the next lever (identity, rung, gates, verdict).
- **Eval evolution**: when the loop notices a gate missing something (a lever that passed
  but broke), it proposes a new gate; the new gate joins `pickle-bench` and future
  keep-decisions.

## 11. Architecture statement

PickleEngine is one engine on **two timescales**. The **slow loop** is the Ralph loop:
overnight agents rewrite the engine — kernels, schedulers, `PICKLE_*` levers — against the
greedy/quality/real benches; nothing merges unless it clears `tools/pickle-gate` (frozen-reference
KL/argmax/PPL, EOS-before-cap termination, downstream QA/code, exact levers bit-identical)
and is promoted only after a cold-boot aidator bench; every result carries a
`pickle-identity` hash, so revert is restore-identity, residue-free. The **fast loop** is
the live server on :8090: DFlash2 speculative decoding with a per-round confidence
controller that estimates token-yield per bucket and selects verification width from
measured per-row cost — the engine learning from the tokens it actually serves. They
combine through the **action ladder** (every change classified r0–r6 with its binding mode
recorded in the commit) and the **Branching-Chain topology** (PROGRESS.md inherits reports,
the two GPUs run parallel trials, periodic sync). What makes it *living* is that both
timescales inhabit one engine under one identity, one ladder, one gate — the same hash that
names an overnight rewrite also names the state a per-step width decision reads.
