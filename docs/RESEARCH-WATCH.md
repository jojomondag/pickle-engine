# Research watch — the engine keeps up with the inference-engine frontier (2026-12-06)

**The rule:** the living engine never evolves from its own benchmarks alone. It *continuously*
watches the inference-engine research frontier — new papers, new ways of thinking, new advances —
and **tests and tries to implement** what matters. Every advance gets a verdict in the ledger
below: `implemented`, `specced`, `testing`, `pending`, or `rejected (why)`. A pending advance is a
lever the loop can pick up, one per iteration, exactly like the NIGHT-ROADMAP queue.

This is the engine's *external* input channel. The internal channel is the benchmark (it finds
what is slow). The research watch finds what *could* be fast.

## Where the engine looks

| Source | What to pull | How to check |
|---|---|---|
| arxiv (cs.DC / inference serving) | new engine papers (SEIS, RSInfer, spec-decode, KV, kernels) | `exa` web search "inference engine LLM serving 2026" |
| Competitor repos | Wezter's **wezgine**, Truespar, Paddock, upstream llama.cpp/vLLM/SGLang releases | `git -C ~/Work/wezgine fetch`; read their commits |
| Kernel-search papers | AccelOpt, KernelBench, autotuning-for-GPU papers | exa search |
| SEIS / RSInfer follow-ups | v2 of either paper, citing papers | exa search "self-evolving inference" |
| Our own experiments | a win that suggests a general principle | log it here, then test the principle |

## The research ledger (advances → verdict → lever)

| Advance | Source | Verdict | Lever / where |
|---|---|---|---|
| Numeric gates vs a frozen reference (KL/argmax/PPL + EOS-termination + vocab audit) | SEIS 2610.04646 | **implemented** | `LIVING-ARCHITECTURE.md` §6, `PICKLE_GATE` |
| Canonical state identity (6-part hash) | RSInfer 2612.05815 | **implemented** | `tools/pickle-identity`, every result |
| Action ladder r0–r6 + binding modes | RSInfer | **implemented** | commit convention, `LIVING-ARCHITECTURE.md` §8 |
| Token-yield-by-bucket speculative policy | SEIS | **implemented** | `SpeculationController`'s YieldTable, `PICKLE_SPEC_YIELD` (default on) |
| Branching topology + sync | SEIS | **implemented** | Track A (aidator) + Track B (desktop) + merge to main |
| Self-release of the running engine | our own | **implemented** | `tools/pickle-release` |
| A8 prefill + screened INT8-TC lm_head + gdn fuse | wezgine | **implemented** | wezgine-boost branch |
| RAM KV tier for >256K context | our own (iter20) | **implemented** | `PICKLE_RAM_KV` |
| Vision encoder (Qwen4-VL) + 3D mRoPE | our own | **implemented** | vision merge |
| Per-round draft confidence → verify width | our own (iter13) | **implemented** | the live decode win (+8%) |
| Parallel 16-cand DFlash2 selector + splice thresholds | wezgine lever 4 | **pending** | stack on iter13's conf controller |
| MinBlocksPerSm=8 block shapes | wezgine lever 5 | **rejected (no effect)** | iter28: identical SASS with MinBlocks 8 vs 4 on gr_up C5..C8 (registers 69-80 < both caps); nothing to A/B |
| Online draft-length distillation (learn from served tokens) | SEIS / TIDE | **pending** | fast loop, idle GPU time |
| Learned KV eviction (vs the RAM tier's LRU) | KV-cache lit / SparseEngine | **pending** | measure nuniq first |
| Hardware-aware spec config search (draft length × precision × strategy) | SpecSearch 2611.22296 | **pending** | cost model over our width set; it names RTX 5090 + DFlash |
| Spec during cache-miss re-prefill (survival-prob early stop) | Callo 2611.18459 | **pending** | connects to iter17 splice resume |
| Chain Cache: resume eviction across turns without re-prefill | SparseEngine 2609.39068 | **specced** | our splice-resume + KV eviction |
| Cost-model gap location per iteration (find the biggest gap to ceiling) | SpecPilot 2611.02501 | **pending** | a loop step: profile → biggest gap → lever |

## Latest research scan (2026-12-06)

Seven 2026 papers, several hitting our exact setup (RTX 5090, DFlash, MoE, long context, agentic
engine). The engine tests/implements these as levers:

- **SpecSearch** (2611.22296) — hardware-aware spec-decode config search. *Names RTX 5090 + DFlash
  directly*: DFlash is 3.50× AR at low concurrency but 0.76× at high concurrency. Jointly optimises
  draft length × precision × strategy with an analytical cost model. → a cost-model-driven search
  over our verify-width set instead of a fixed width.
- **TIDE** (2602.05145) — self-improving draft engine. Reuses target hidden states as training
  signals (zero-overhead draft adaptation), adaptive enable/disable of speculation, EMA short/long
  acceptance averages to detect distribution shift. → our fast loop's draft learning + the EMA shift
  detector on top of iter13's confidence controller.
- **SpecPilot** (2611.02501) — an autonomous agentic loop *for* spec decoding: a cost model locates
  the largest gap to the ceiling each round, parallel agents explore, token forcing catches reward
  hacking, structured memory carries validated mechanisms. → validates our Ralph loop; adds a
  "profile → biggest gap → lever" step.
- **µSmith** (2612.02898) — coding agents build a *specialised* serving engine from scratch; every
  serving step is an explicit kernel graph; agents log every trial. → the agentic-engine thesis our
  whole repo is; the kernel-graph view hints at fusing more of our T=8 step.
- **SparseEngine** (2609.39068) — sparse-first engine, 15 cache methods, Chain Cache resumes
  eviction-based methods across turns, prefix-cache pruning. 9.8–12.1× decode on 128K. → our RAM KV
  tier + splice-resume; a learned/spARSE eviction instead of LRU.
- **Callo** (2611.18459) — spec decoding on *invalidated* KV under prefill-decode disaggregation;
  early-stops drafting when survival probability < θ. → speculate during our cache-miss re-prefill
  (iter17), with a survival-prob early stop.
- **RTP-LLM** (2605.29639) — prefill-decode disaggregation + hierarchical multi-tiered KV + adaptive
  KV quantisation. → confirms the RAM tier's multi-tier design; adaptive KV quant is a new lever.

## Pending queue (the loop picks one per iteration)

Order matters; the loop works it top-down, but a benchmark finding outranks the queue.

1. ~~Parallel 16-cand selector~~ — **settled iter22/23** (auto: parallel when greedy, serial under sampling; gamma 1.25 kept). Was: (wezgine lever 4) — highest
   expected value: stacks on the iter13 confidence controller, targets SVG/codegen acceptance.
2. ~~MinBlocksPerSm=8 shapes~~ — **closed iter28**: null test, the compiler emits identical kernel code for 8 vs 4.
3. ~~YieldTable / SpecWidthPolicy (SEIS spec policy)~~ — **implemented**: the controller's
   `YieldTable` (`PICKLE_SPEC_YIELD`, default on) picks the width by measured tokens per step
   millisecond per (source, observed-acceptance bucket, width), blended toward the model.
4. **Online draft distillation** — the fast loop learning draft length from served tokens.
5. **Learned KV eviction** — after measuring `nuniq` (the open lead).

When the queue empties, the loop does a **research scan**: web-search the sources above for a
new advance, log it in the ledger, add its lever to the queue. Then keep going.

## Loop integration

- `RALPH.md` step 1 reads this file (after RESOURCES, before/with NIGHT-ROADMAP): the research
  watch is part of the standing context.
- Each iteration: if the pending queue has an item, it is a candidate lever (test/implement it,
  one per iteration, same keep-rules). If the queue is empty, do a research scan first.
- Every advance the loop learns about (from a paper, a competitor, or its own experiment) is
  **appended to the ledger** with a verdict — the ledger is the engine's memory of the frontier.
- A `rejected` verdict says *why* (so the loop does not re-try it), e.g. iter11's NVFP4 lm_head
  proxy was rejected: real 764→422, QA 12, code 0.