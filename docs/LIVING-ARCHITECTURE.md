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
| Frozen reference + KL/argmax/PPL gate | `bench/pickle-bench` gains a reference output + a KL/argmax/PPL gate (a `PICKLE_GATE` step) |
| Termination probe | bench asserts EOS fires before the cap on short prompts |
| Downstream gate | our QA 20/20 + code 5/5 *are* the downstream gate — formalize as a keep-rule |
| Reward-hacking audit | a documented inspection step: vocab/output-head coverage, EOS kept |
| State identity | a `pickle-identity` hash over (source tree, config, weights) recorded with every `results/*.json`; revert = restore identity |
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

## 6. Gates — the frozen reference and `PICKLE_GATE`

Every candidate the loop promotes passes a gate against a **frozen reference** — a
snapshot of the engine at the last promoted milestone, benched cold on aidator, stored as
`results/gate/ref-<identity>.json`. The reference is never re-benched mid-session; it is
re-frozen only when a candidate is promoted.

### 6.1 Thresholds

| Gate | Metric | Threshold | Env knob |
|---|---|---|---|
| Distribution | PPL ratio candidate/reference | `<= 1.05` | `PICKLE_GATE_PPL_MAX` |
| Distribution | mean KL(vanilla ‖ candidate) — direction matters | `<= 0.05` | `PICKLE_GATE_KL_MAX` |
| Distribution | top-1 / argmax agreement | `>= 0.88` floor, `>= 0.90` preferred | `PICKLE_GATE_ARGMAX_MIN` |
| Termination | short generations hit EOS before cap | 32/32 prompts | `PICKLE_GATE_EOS` |
| Downstream | QA (20 questions) | `20/20` promote, `>= 19/20` keep | `PICKLE_GATE_QA_MIN` |
| Downstream | code (5 tasks) | `5/5` promote, `>= 4/5` keep | `PICKLE_GATE_CODE_MIN` |
| Audit | vocab/output-head coverage | exact, no dropped rows | `PICKLE_GATE_AUDIT` |

Two distinct bars, do not conflate them:
- **Promotion gate** (above): QA 20/20, code 5/5. A 19/20 candidate may be *kept* but never *promoted*.
- **Keep-rule floor** (existing loop rule): QA >= 19/20, code >= 4/5, real-settings decode
  improves beyond noise, no greedy metric > 3 % below best, exact levers bit-identical.

### 6.2 Integration into `bench/pickle-bench`

The identity is computed *inside the flock*, before any engine launch, and exported as
`PICKLE_IDENTITY` so the engine and every artifact inherit it. `PICKLE_GATE=1` makes the
bench run a second, cold engine launch that dumps per-position logits for the bench
prompts; the gate then computes KL/argmax/PPL against the frozen reference and the
termination probe. The gate report (pass/fail per gate + the numbers) is appended to the
result json and read by the loop to keep/revert.

## 7. State identity

`tools/pickle-identity` computes `SHA256[:16](Fsrc, Ccfg, Dlock, Ttopo, Aweights, Phw)`:

| Input | PickleEngine source |
|---|---|
| Fsrc | git tree hash (+ working-tree diff when dirty) |
| Ccfg | model `config.json` + the canonical `PICKLE_*` knobs |
| Dlock | build type (`CMAKE_BUILD_TYPE`) |
| Ttopo | GPU name + bus id (`nvidia-smi`) |
| Aweights | safetensors index + per-file sizes (a manifest, not the bytes) |
| Phw | driver, max SM clock, memory |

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
greedy/quality/real benches; nothing merges unless it clears `PICKLE_GATE` (frozen-reference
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
