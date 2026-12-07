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
| Numeric gates vs a frozen reference (KL/argmax/PPL + EOS-termination + vocab audit) | SEIS 2610.04646 | **implemented on branch `iter32-gate` (iter32 W3), not yet in pickle-bench**: `tools/pickle-gate` + `qwengine-profile --gate`; 8010 teacher-forced rows (7370 prefill: chat/code/SVG/prose/tool-JSON/100K-depth; 640 decode-path T=1), per-machine frozen top-32 reference, termination via a real server, ~30 s per check. Floor: run-to-run bit-identical; chunk shift argmax 0.998, mean KL 6.9e-4. Wrong checkpoint FAILs (argmax 0.918), `PICKLE_SMALL_PREFILL=1` FAILs (argmax 0.959). Vocab audit still manual | `LIVING-ARCHITECTURE.md` §6 |
| Canonical state identity (6-part hash) | RSInfer 2612.05815 | **implemented; fixed iter32 W3** (now hashes engine sources only + a source-derived knob whitelist; docs/PROGRESS commits and PICKLE_BENCH/HOST no longer change it) | `tools/pickle-identity`, every result |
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
| Draft-vocab subset (smaller draft head) | our own (sup-draft-vocab, iter28) | **rejected (loss)** | head is 1.3 % of a round; the measured A/B lost |
| DRY sampler while thinking | our own (sup-dry-thinking, iter28) | **rejected (no speed effect)** | closed by the round budget |
| Shared-expert fold into routed MoE | our own (sup-shared-expert-fold, iter28) | **rejected (loss)** | already overlapped on the aux stream; ceiling <= 6 %, measured a loss |
| Schema/FSM-filled tool-call drafts + retrieval of earlier tool calls (lossless, target verifies every token) | ToolSpec arXiv 2604.13519 (opened, HTML v2) | **pending** | queue 7: forced-token fill of the DFlash row on tool-call JSON |
| Grammar engine as a second drafter (forced tokens fill the draft row past the model proposal) | Grammar-as-a-Drafter arXiv 2611.28349 (opened) | **pending (lossless variant only)** | queue 7; their accept-without-logits mode is NOT lossless (grammar fixes text, not tokens) and is rejected for us |
| Slot-parallel argument drafting for tool calls | SchemaFill arXiv 2610.07086 (abstract only) | **pending, low** | batch-oriented throughput claim (4.05x); revisit after queue 7 |
| Out-of-order semantic speculation for tool calls | OoO-Spec arXiv 2608.00814 (not opened) | **unverified** | — |
| Suffix-tree drafting for agentic workloads, hybrid with a model drafter | SuffixDecoding arXiv 2411.04975 (search snippet + project page listing only) | **pending** | queue 6: splice suffix lookup after the DFlash prefix (Basalt `src/spec/suffix_drafter.cpp`, `session_engine.cpp:864/1004`) |
| Structure-isolated drafting for agents at large batch | AgentSpec arXiv 2608.24004 (abstract) | **rejected (batch-scale problem; we serve batch 1)** | — |
| Test-time draft adaptation from the verify signal (draft = student, target = teacher), +41 % mean / +72 % max acceptance length over DFlash/EAGLE-3 | Test-Time Speculation arXiv 2605.09329 (abstract) | **pending** | queue 4 (online draft distillation), refined as queue 8 |
| On-policy (reverse-KL) distillation of a diffusion drafter + online length head | AdaFlash arXiv 2607.19223 (abstract) | **pending** | queue 8 (offline variant first) |
| Acceptance-derived weights / distributional loss for DFlash training | arXiv 2610.28355 (search snippet only) | **unverified** | input to queue 8's loss |
| Ceiling-clipped acceptance histograms; post-train the drafter to a longer block (B16→B24) instead of widening at inference | arXiv 2608.30427 (abstract) | **pending** | queue 10: read our T=8 ceiling bin first |
| Windowed draft attention at 1M context (sink + 4K window, acceptance unchanged) | Windowed-MTP arXiv 2607.21535 (alphaxiv abstract) | **rejected (already done)** | our DFlash draft already uses sliding-window attention (`dflash_swa_split_kernel`, `kDflashSlidingWindow`) |
| Restore state from stored activations instead of KV or recompute (TTFT -1.93x vs KV offload, -5.73x vs recompute) | HCache arXiv 2410.05004, EuroSys'25 (abstract) | **pending** | supervisor branch sup-kv-persist (save/restore KV across a restart) is the first step; HCache is the follow-up if disk I/O dominates |
| File-system persistent KV cache, restored output checked equal after re-creating the engine | TensorRT-LLM KV Cache Connector docs (search snippet only) | **unverified** | same lever as sup-kv-persist |
| Output-centric MoE decode kernels ("warp decode": one warp per output neuron, routing weight folded into down-proj, no gather/scatter buffers), 1.84x on B200 | Cursor blog cursor.com/blog/warp-decode (opened) | **pending** | queue 9: roofline check of moe_up/down first |
| Calibration-free channel selection in MoE experts (reads 17.8 % of expert weights) | arXiv 2610.37386 (abstract) | **rejected (lossy: 98.1 % of full accuracy; breaks greedy correctness)** | — |
| Host/GPU overlap scheduling (SGLang Spec V2 + DFlash) | lmsys.org blog 2026-06-15 (opened) | **rejected (ceiling ~0: our host gap is 0.2 % of a round)** | — |
| Short fresh parts (<= 64 tokens) go through the decode/verify windows instead of batched prefill | Strata `program/generate.cpp:20903-20924`, Basalt `models/qwen4exp/serve/qfn_slots.cpp:337` (read locally) | **pending** | queue 11 (coordinate with iter29 W1 delta-prefill) |
| n-gram drafter runs before the model drafter, first non-empty draft wins; ngram-mod resets after low acceptance | llama.cpp `common/speculative.cpp:3345-3357, 3564, 2704` (read locally, commit 489b744) | **pending** | input to queue 6 |
| llama.cpp b9235: fix of acceptance logic in combined ngram + draft configs | newreleases.io release page (search snippet only) | **unverified** | — |
| Draft tree from one DFlash pass (best-first top-B prefixes of the per-position marginals, ancestor-only mask, one target pass); best budgets 256-512 on dense Qwen3-4B/8B/Coder-30B-A3B, e.g. tau 7.79 -> 10.73 at T=0 | DDTree arXiv 2604.12989 (opened, HTML v1) | **pending, as a fork inside 8 rows** | queue 16. Its walk (sample from the target, follow a matching child) is lossless under sampling but uses no q; results only at best budget, no batch-1 row-cost model, B <= 8 not reported |
| Cost-aware / adaptive budget for diffusion draft trees (expected tokens per unit time, unimodal under convex verify cost, per-round greedy stop) | CaDDTree arXiv 2606.01813, BASTION arXiv 2605.29727 (abstracts only) | **pending, folded into queue 16** | our YieldTable already does the per-round cost side; useful only once a tree exists |
| Exact level-parallel tree verifier (TEV) + exit-guided drafter training (+13 % block length, +14 % over DDTree) | arXiv 2610.11750 (abstract only) | **unverified** | input to queue 16/18 if a tree is built |
| Learned survival head to prune diffusion draft trees (2H+2 params) | D3Tree arXiv 2611.11371 (abstract only) | **rejected for now** | gains are at 64 concurrent requests on VL verifiers; at batch 1 whole trees are verified |
| K mode embeddings -> K coherent draft blocks from one pass; product-ranked trees are 27-33 % "chimeras" | Multi-Future Drafting arXiv 2611.13017 (abstract only) | **unverified, low** | needs drafter retraining; +5-8 % over the best single-mode tree; revisit only if queue 16 shows tree headroom |
| Tree verify for Gated-DeltaNet hybrids via a tree WY transform (no per-node state snapshots); on Qwen3.5-35B-A3B MTP depth 3: acceptance 3.24 (chain) -> 3.58 with 39 nodes, "not yet a throughput win" (graph capture lost, ancestor mask), greedy only, bf16-tolerance not bit-identical | TreeWY arXiv 2608.20961 (opened, HTML) | **negative evidence (recorded)** | the measured reason queue 16 is a small fork inside the existing 8 rows, not a wide tree |
| DFlash on GDN-MoE at batch 1 (Qwen3.6-35B-A3B, A100): GPU-side length selection (1.19-1.25x), **routing correction** (run row w0+1 through layer 0's router, count experts it adds beyond rows 1..w0, keep it only if p_accept > rho * added latency: 1.06x), block-parallel GDN commit (1.05x); 1.30-1.33x over DFlash. Width fixed before the acceptance draws keeps sampling exact (their Prop. 2) | HybridSpec arXiv 2611.04055 (opened, HTML, first 100K chars; sampling appendix E.6 not read) | **pending (routing correction only)** | queue 17. Length selection and the GDN commit are what we already have (confidence controller + YieldTable; verify row ~6.5 % of a T=8 step) |
| Unified multi-step x multi-draft verification | UniVer arXiv 2605.04543 (search snippet only) | **unverified** | — |
| Systematic comparison of i.i.d. multi-path verifiers (Traversal Verification best, +18 % block efficiency over naive tree); for deterministic top-k siblings only NSS (sample-and-match) is valid, mixed top-(k-1) + one without replacement per Hu et al. | arXiv 2602.16994 (opened, HTML, first 100K chars); Traversal Verification arXiv 2505.12398 (snippet) | **input to queue 16** | decides the acceptance rule of a fork on our deterministic top-16 candidates |
| On-policy distillation of the drafter with target-assisted rollout and error-position replay; +13 % over DFlash (metric not given in the abstract), SFT plateaus because the drafter is trained off-policy | Draft-OPD arXiv 2605.29343 (abstract only), EMNLP 2026 | **pending** | queue 18 = the body-level recipe for queue 14 (do not start before queue 14's recall test) |
| Suffix automaton over session + cross-session memory for agent decoding | AgentSAM in AgentInfer arXiv 2512.18337 (abstract only: no ablation of the cross-session part) | **pending, low** | queue 19 (offline hit-rate test on the recorded turns first) |
| Incremental / boundary-aware tokenisation of long agent histories (185 -> 11 ms), prefix-tokenisation cache, tokeniser off the host | SemiAnalysis InferenceX AgentX page (snippet), TensorRT-LLM prefix-tokenization-cache docs (snippet), arXiv 2610.13325 (snippet) | **rejected (already implemented)** | our incremental prepare (sup-turn-fixed-cost, iter31) + parallel tokenizer (iter32 W1) do this; steady fixed cost is 8-9 ms |
| Responses API `previous_response_id` (vLLM: opt-in store, history re-hydrated as text, KV reuse only via prefix caching; llama.cpp: /v1/responses converts to chat completions) | vLLM docs + llama.cpp issue 19138 (search snippets) | **rejected (no gain for us)** | it saves only JSON transfer/parse (2.2 ms at 172K) and needs a client change; KV prefix reuse is already ours |
| SGLang streaming sessions (KV in a session slot outside the radix tree); stateful sequence pool for multi-agent tool calls (2.1x per turn over vLLM/SGLang) | NVIDIA Dynamo SGLang agent docs (snippet); arXiv 2605.26289 (snippet only) | **rejected (already have it) / unverified** | = our ConversationCache + SessionStore |
| Chunked-prefill attention over a long KV (CompactAttention, 2.72x attention at 128K) | search snippet only | **rejected (not our bottleneck; likely sparse = not exact)** | at T=196 attention (QSA) is 5.8 ms of the ~20 ms fixed chunk cost; MoE reads 11, GDN 8.5, GR 6.9 (PROGRESS iter29) |
| Basalt 2026-12-06: DFlash2 context commit started on the drafter stream beside the head (per round 5053 -> 4964 us on a 5090); drafter kernels under PDL + fused elementwise tails (0.689 -> 0.608 ms a round) | engine-refs/basalt 7e84cb35, a18bf69c (read locally) | **rejected (already done here)** | our `dflash_context_project_async` (bg stream) and PDL in `kernels/dflash/dflash.cu` cover both |
| Strata 2026-12-05 C1 structured-output drafting: consensus lookup (2+ occurrences agree), numeric-progression drafter, MTP chain gated by product of top-1 probs | engine-refs/strata de8d8c508 (read locally) | **rejected (covered)** | consensus lookup = the multi-occurrence key closed in iter32 (queue 12); the gate = our confidence controller; numeric progressions are not a measured class in bash tool calls |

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
   (2026-12-07: see item 8 for the concrete, testable form.)
5. ~~Learned KV eviction~~ — **parked**: the round budget puts its ceiling at 0 % for decode below 256K;
   real turns are 144K deep. Revisit only for >256K sessions.
- Also closed in iter28 (were supervisor levers, listed here so nobody re-tries them): draft-vocab subset
  (loss), DRY while thinking (no speed effect), shared-expert fold (loss), MinBlocksPerSm (null, item 2).

### Research scan 2026-12-07 (iter29 W5), aimed at the measured real-turn shares

The shares every estimate below derives from (PROGRESS.md, supervisor sections of 2026-12-07): real turns are
~144K deep, 98 % cached, ~120 output tokens, 97 % end in tool-call JSON, 39 % think. Wall = decode 70 %,
small-delta prefill at depth 22 %, fixed per-turn cost 7 %; cache misses (3 % of turns, mostly restarts) are 25 % of
wall. In a decode round: +10 % relative acceptance = +6.4 % decode (= ~4.5 % of wall); DFlash draft step 15.3 %;
verify streaming GDN 23 %, GR 17 %, MoE 30 %. All gains below are ESTIMATES (share x plausible fraction), not
measurements. Supervisor branch sup-json-accept (`results/agent-*.analysis.txt` there) measured on synthetic 70K
agent turns: oracle best-of(DFlash, lookup) +31-37 % tokens, splice lookup after the DFlash prefix +28-33 % tok/s
(cap 8), wider verify cap 16 -6 %; rejection classes: struct +10-45 %, copy +7-32 %, free +6-19 % tokens.

6. **Splice suffix lookup after the DFlash prefix (tool-call turns).** When the DFlash block's tail has low
   confidence and the context has a suffix match, fill the rest of the 8-wide row from the lookup continuation
   (Basalt `session_engine.cpp:1004` tail extension; long-order key `suffix_drafter.cpp:68` finds old copies at depth).
   Gain (est.): sup-json-accept's ceiling is +28-33 % tok/s on tool-call turns; if half is realised on the ~70 %
   decode share of mostly tool-call turns, ~+5-10 % of real-turn wall. Test (<20 min): implement behind
   `PICKLE_SPLICE_LOOKUP`, A/B with ab-real.py on the agent-turn workload (sup2's real_agent once merged) at seeds 8
   rounds 4, plus one greedy pickle-bench for the guardrail. Effort medium (engine already has lookup + DFlash
   sources and a splice path; this is the row composition); risk low (verify keeps it lossless). Sources: sup3
   ceiling, Basalt, SuffixDecoding 2411.04975.
7. **Forced-token fill of the draft row on tool-call JSON (lossless grammar drafter).** Where the Qwen tool-call
   format or the request's tool schema allows exactly one next token (`<tool_call>`, `{"name": "`, known keys,
   `", "arguments": {`, closing braces), put it in the draft row after the DFlash proposal; the target still
   verifies every position. Gain (est.): 'struct' rejections are +10-45 % tokens on tool JSON; tool JSON is ~23 %
   of output chars but most of the non-thinking turns' decode; ~+1-4 % of wall. Test (<20 min): first offline, replay
   sup3's traces with a forced-token oracle (no GPU); then behind `PICKLE_FORCED_DRAFT` on the agent workload.
   Effort medium (a small FSM for the tool-call wrapper + schema keys, no general grammar engine); risk low if
   verification stays (never use GaaD's accept-without-logits mode: not lossless). Sources: ToolSpec 2604.13519,
   Grammar-as-a-Drafter 2611.28349.
8. **(iter31: feasibility passed on synthetic tool-call turns, head-only, gated to tool calls, branch iter31-draft-adapt; must be re-scored on REAL-turn dumps before building; a global sharper draft temperature alone was measured and dropped, iter31-draft-cal.)** **Draft adaptation to the served distribution (offline first, then online).** Distil the DFlash draft on the
   target's own outputs for agent/tool-call turns (hidden states + target distribution; reverse-KL / acceptance-
   weighted loss), offline on locally recorded traffic (data never leaves the machine); online test-time updates
   (TTS) only if the offline step pays. Gain (est.): TTS reports +41 % mean acceptance length over DFlash; even
   +10 % relative acceptance = +6.4 % decode = ~4.5 % of wall, +20 % = ~9 %. Test (<20 min): dump hidden states +
   target top-k for 40 agent turns, fine-tune the draft's last layer for a few hundred steps in PyTorch, measure
   teacher-forced acceptance on 10 held-out turns vs the stock draft (no engine change); build only if >= +5 %
   relative. Effort high (training pipeline), risk medium (overfitting to one session; keep a held-out set).
   Sources: TTS 2605.09329, AdaFlash 2607.19223, TIDE 2602.05145, 2610.28355 (unverified).
9. **MoE decode bandwidth check, then an output-centric expert kernel.** Measure achieved GB/s of moe_up/moe_down
   (and gdn_qkvz) at T=2..8 against the 5090's ~1.79 TB/s; if MoE runs below ~75 % of roofline, try warp-decode's
   layout (one warp per output neuron, gate+up in one pass, routing weight folded into down, no per-expert
   buffers). Gain (est.): MoE is ~30 % of a round; a 15 % faster MoE = ~4.5 % decode = ~3 % of wall; 0 if already
   near roofline. Test (<20 min): `qwengine-profile --widths 2,3,4,8 --pos 1500` + bytes per kernel -> GB/s table.
   Effort: check low, kernel high; risk: bit-exactness (summation order changes; gate on argmax/KL).
   Source: cursor.com/blog/warp-decode.
10. **Read the ceiling bin of the acceptance histogram at T=8.** If many T=8 rounds accept all 7 drafts, the
    block cap strands speed; the fix is a drafter post-trained to a longer block (B16->B24 gave +5.7 -> +10.2 %
    median decode in 2608.30427), not a wider verify at inference (sup3: cap 16 = -6 %). Gain (est.): unknown until
    the histogram; likely <= 2 % of wall. Test (<20 min, no GPU): histogram from existing `PICKLE_ROUND_TRACE`
    traces. Effort low for the check, high for retraining. Source: arXiv 2608.30427.
11. ~~Small deltas through the verify windows~~ **closed iter31**: windows lose above T~16 (38 vs 21 ms at T=64); the real fix was the small-T launch grids (PICKLE_SMALL_PREFILL, merged default off). Was: **Small deltas through the verify windows.** Basalt/Strata send fresh parts of <= 64 tokens through the
    decode windows (graphed; Strata's comment cites ~16 ms/token in a window vs ~300 ms per batched run on its
    stack). Ours: ~400 new tokens at depth take ~55 ms of a 70 ms TTFT. Gain (est.): prefill 22 % + fixed 7 % of
    wall; only the short-delta turns (median uncached 119 tokens) benefit, ~0-5 % of wall. Test (<20 min): first
    measure prefill time vs T (16, 32, 64, 128, 400) at 100K depth against T/8 verify rounds; build only where
    windows win. Effort medium, risk low (bit-identical KV is checkable). Coordinate with iter29 W1
    (`iter29-delta-prefill`). Sources: Strata `program/generate.cpp:20903`, Basalt `qfn_slots.cpp:337`.

12. ~~Better lookup key (several occurrences)~~ **closed iter32**: best realisable rule +1.1-2.2 % time-adjusted on real turns; hindsight best-of-8 +2.5-3.1 %. The gap is the lookup-vs-DFlash choice and mid-block copies, not the key.
13. ~~Selector-head draft adaptation (item 8, head-only)~~ **closed iter32 for real turns**: +1.9-2.8 % tokens/round at best (TV loss); the synthetic-trained head is -10..-12 % on real turns. Item 8 survives only as body-level training.
14. ~~DFlash candidate recall on free argument text~~ **closed iter33 (W2, real dumps)**: wider candidate sets give -0.1 % (32) / -0.2 % (64) tokens/round with the stock selector, +0.6-0.9 pp with a retrained head, less than their cost; a body-level proxy (rank-256 adapter) +1.0-1.5 %. 61-62 % of free-argument first rejections already have the true token inside the 16: the loss is the selector's q (perfect selector at 16 = +25 %), not recall. Was: **DFlash candidate recall on free argument text** (iter32 W4+W5): the true token is in the 16 candidates only 61-63 % of the time there (25 % of slots). Test offline on real dumps: recall at 32/64 candidates and what a body-level fine-tune gains; build only if >= +5 % tokens/round ESTIMATED on held-out real turns.
15. **Mid-block copy splice**: 39-40 % of copy rejections have the copy starting inside the block; score with tools/lookup_key_oracle.py first.

### Research scan 2026-12-07 (iter33 W5), aimed at the classes still open
Shares used below (PROGRESS iter32/33): real-turn wall = decode ~58 %, small-delta prefill ~20 %, per-turn host rest;
~4.0 tokens per verify round; a verify row ~6.5 % of a T=8 step; free argument text = 23 % of first rejections
(acceptance 0.61, true token in DFlash's 16 candidates 61-63 %). A relative gain x in tokens per round at equal round
cost saves ~0.58 * x / (1 + x) of wall. All gains are ESTIMATED. Directions with nothing new: small-delta prefill
(attention is 5.8 of the ~20 ms fixed chunk cost; no exact trick for the MoE/GDN/GR weight reads found), per-turn host
cost (incremental templating/tokenising and KV session reuse are already ours; `previous_response_id` saves only the
JSON parse), and the competitor checkouts (Basalt's drafter-commit overlap and PDL are already here; Strata's consensus
lookup is the closed queue 12).

16. **Fork verify inside the 8 rows (a one-node draft tree from the same DFlash pass).** Replace the weakest tail rows
    of the chain with 1-2 sibling leaves (DFlash's next-ranked candidates) at the least confident position; siblings
    attend to the shared prefix but not to each other; if a sibling wins, the round ends there with its bonus token.
    No extra rows, so no extra verify cost beyond the mask. Gain (est.): +1-4 % tokens/round = ~0.6-2.2 % of wall;
    the lower end is likelier (TreeWY on Qwen3.5-35B-A3B: 39 nodes lift acceptance only 3.24 -> 3.58 and do not pay).
    Test (<20 min, offline, desktop): on the real-turn dumps of iter32 W5 / iter33 W2 (16 candidates + draft probs per
    position, the target distribution or at least its sampled token), simulate chain-8 vs fork shapes (6+2, 7+1) with
    the NSS rule and report tokens per round on held-out sessions; build only at >= +4 %. Effort high (attention mask
    for sibling rows; GDN leaf rows read the state at the fork, the commit does one extra GDN step for an accepted
    sibling); risk medium (graph capture per shape). Lossless: with deterministic top-k siblings, sample the target
    token at the fork and follow the child that equals it (NSS, exactly the target's sample); the q-ratio rule is valid
    only on the first child, then fall back to the residual (2602.16994; RRS without replacement for sampled siblings).
    Sources: DDTree 2604.12989, CaDDTree 2606.01813, BASTION 2605.29727, TreeWY 2608.20961.
17. **Expert-union-aware width (HybridSpec's routing correction).** Before committing to width w0+1, run the extra
    row through layer 0's router, count the experts it adds beyond rows 1..w0 (nuniq at T=8 is 12-35, mean ~22, so the
    marginal row cost varies a lot), and keep the row only if its acceptance estimate exceeds rho * the added latency.
    Gain (est.): HybridSpec measures 1.06x for this component on A100; MoE is ~30 % of our round, so +1-3 % decode =
    ~0.6-1.7 % of wall. Test (<20 min, GPU): extend the PICKLE_MOE_NUNIQ counter to all layers, replay real turns at
    fixed widths 4-8, regress step time on (T, total unique experts); close if slope x the per-row spread of new
    experts is < 1 % of a step; else simulate the rule on the round trace. Effort medium (needs the decision on the
    device, e.g. conditional graph nodes, or the extra host sync eats it); risk low-medium. Lossless under sampling:
    the width is fixed before any acceptance draw (HybridSpec Prop. 2); greedy texts can still change with width
    through the screened head (sup-greedy-width, 0.73 %), as with every width lever. Source: HybridSpec 2611.04055.
18. **Body-level on-policy drafter distillation with error-position replay (the recipe for queue 14).** Train the
    DFlash body (not just the selector head) on blocks the drafter itself proposed on real turns, weighted to the
    positions where verification rejected, with the target's distribution as teacher (reverse-KL / acceptance loss).
    Gain (est.): Draft-OPD reports +13 % over SFT DFlash on general text; if +5-10 % tokens/round survives on held-out
    real turns, ~2.8-5.3 % of wall; do not start unless queue 14 shows the true token is reachable (recall at 32/64).
    Test (<20 min after queue 14's dumps exist): iter32 W5's pipeline (272 real turns, session split), fine-tune the last
    drafter layer + head on error positions of 40 turns for a few hundred steps, teacher-forced tokens/round on
    held-out sessions; build only at >= +5 %. Effort high, risk medium (overfit to one user's sessions; data stays on
    the desktop). Lossless: drafter-only change, the target verifies every token. Sources: Draft-OPD 2605.29343,
    AdaFlash 2607.19223, TTS 2605.09329.
19. **Cross-session suffix index (outputs of the user's earlier sessions).** W4 found 95 % of free-argument rejections
    have no verbatim copy in the context; a suffix index over earlier sessions' generated tool calls (SuffixDecoding's
    global tree, AgentSAM's cross-session memory) may still hold them (recurring commands, paths, flags). Gain (est.):
    0-1.5 % of wall. Test (<20 min, offline, desktop): index the outputs of sessions strictly earlier in time from the
    recorded turns; at each first-rejection position of the real round trace where the in-context lookup had nothing,
    count proposals with >= 2 correct next tokens (key >= 4 tokens) and convert to time-adjusted tokens/round with
    W4's oracle; build only at >= +2 %. Effort medium (an index beside the existing lookup); risk low. Lossless:
    proposals only. Privacy: the index lives in the server's RAM, never in logs or the repo. Sources: SuffixDecoding
    2411.04975, AgentSAM 2512.18337 (abstract only).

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