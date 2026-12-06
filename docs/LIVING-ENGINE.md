# Living inference engine — research (2026-12-06, Fable 5.2)

Question: does the concept of a **living inference engine** exist, and under what names?

## Short answer

**As a named term: no.** "Living inference engine" has zero established hits.
**As a concept: yes** — and it got its first papers in the last two months. The
established words for the idea are **"self-evolving"** and **"(recursively)
self-improving"**. "Living" is free for us to claim.

## The two papers that describe our Ralph loop almost exactly

- **SEIS: Self-Evolving Inference Systems** (UChicago, Oct 2026,
  <https://arxiv.org/html/2610.04646v1>). Coding agents optimize a whole serving
  engine (mini-sglang) in chained sessions of up to two hours, each inheriting the
  previous code and reports. Code is kept only if it passes gates: perplexity
  within 5%, mean KL ≤ 0.05, argmax agreement ≥ 90%. Reports 3.27× the vanilla
  engine's throughput. One evolved engine silently dropped ~39% of vocabulary
  rows; code inspection caught it, not the metrics.
- **RSInfer** (HKUST + Alibaba, Dec 2026, <https://arxiv.org/pdf/2612.05815>).
  Calls it "Recursive Self-Improvement" of a *live* serving engine: agents rewrite
  schedulers, caches and kernels every few minutes through a transactional `apply`
  step with rollback; updates commit in 1–2 s instead of a restart. Notes that
  in-place edits silently corrupt outputs with no runtime error.

Both preprints. (Read through a summarizing fetch; later sections truncated.)

## Related concepts (with sources)

| Concept | Source |
|---|---|
| Agent loop with fixed prompt + external checks | Ralph loop (Huntley) <https://ghuntley.com/loop/>, Thoughtworks Radar |
| Overnight keep-or-revert metric ratchet | Karpathy autoresearch <https://github.com/karpathy/autoresearch> |
| Self-modifying agent validated by benchmarks | Darwin Gödel Machine <https://arxiv.org/abs/2505.22954>, SICA, Live-SWE-agent |
| Agents that write/evolve GPU kernels | AccelOpt, STARK, EvoEngineer, GPU Kernel Scientist, KernelEvolve (Meta), AMD GEAK |
| Classic auto-tuning with search + cost model | Ansor <https://arxiv.org/pdf/2006.06762v3>, TVM MetaSchedule |
| Draft model distilled online from traffic | Online Speculative Decoding <https://arxiv.org/abs/2310.07177v4> |
| Draft length tuned at runtime from acceptance | SmartSpec/TurboSpec, AdaSpec, GammaTune, TableTune |
| Learned/workload-aware KV-cache eviction | SAECache, KVCache in the Wild, WAKMan, CacheWise |
| Weights/memory that adapt in use | SEAL <https://arxiv.org/abs/2506.10943>, Test-Time Learning, continual learning survey |
| Self-managing systems (2003 umbrella term) | Autonomic computing (Kephart & Chess) |
| Safety of self-evolving systems | <https://arxiv.org/pdf/2606.23075> |

Unverified-from-memory: Schmidhuber's Gödel machine (cs/0309048), sleep-time
compute (2504.13171), KernelBench (2502.10517), FFTW/ATLAS as the original
self-tuning libraries, Pavlo's "self-driving DBMS" (CIDR 2017).

## Evaluation of the candidate axes for PickleEngine

- **(a) Agent-driven overnight self-optimization (our Ralph loop):** the strongest
  axis, and now *named* in the literature (SEIS, RSInfer). Our two-GPU bench +
  quality QA are the same kind of gate.
- **(b) Runtime kernel auto-tuning:** 20 years of prior art ("auto-tuning").
  Useful, but self-tuning rather than living.
- **(c) Learning speculative decoding:** well established. Draft-length control is
  cheap; online distillation of the draft is the part that actually learns from use.
- **(d) Learning KV/RAM tier:** active 2026 topic, modest gains (~4% hit ratio in
  one production study). For a single-user assistant, recency + pinning is probably
  close to optimal.
- **(e) Per-user adaptation:** continual/test-time learning — a property of the
  model and memory layer, not the engine. Highest risk (forgetting, drift).
- **(f) Self-updating docs/benchmarks:** nobody names this as an engine property;
  SEIS's "written reports inherited by the next session" is the same mechanism.

## Naming

"Living" is free to claim, but it is our coinage. "Self-evolving inference engine"
is what people will search for. One distinction (Fable's synthesis, not from a
source): papers say "self-evolving" for offline code change (a) and
"adaptive/online" for runtime learning (c, d). **"Living" could honestly mean both
loops in one engine — which no paper found combines.**

## What a living inference engine could mean for PickleEngine

1. **Two timescales, one engine:** a slow loop where the agent rewrites code
   overnight, and a fast loop where the running engine learns from tokens it
   serves. That combination is the unclaimed ground.
2. **Adopt SEIS's numeric gates:** add KL and argmax-agreement thresholds against a
   frozen reference next to the greedy guardrail — silent corruption is the failure
   both papers hit.
3. **Make changes transactional:** RSInfer's apply-and-rollback with a state hash
   would let the loop try changes on the live engine without a restart.
4. **Feed real usage back to the loop:** log Fast Friend's actual prompt shapes and
   acceptance rates; let the overnight bench replay them instead of synthetic
   workloads.
5. **Online draft learning:** distill the draft (or tune draft length) from the
   target's corrections on our own traffic during idle GPU time.
6. **Treat reports as memory:** each iteration's written findings become the next
   iteration's input (we already do this via PROGRESS.md).