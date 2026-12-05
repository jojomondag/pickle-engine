# Porting TensorFold's speed work to PickleEngine (analysis 2026-12-05)

Source: ~/Work/qwen38-27b-vision-rtx-5090 (TensorFold, Qwen3.8-27B dense + MTP drafter, multi-stream), serve.sh A/B
notes, research/engine-arms-2026-11-30/*, research/measured-2026-11-2{9,30}.md, fable/D-drafter.md.

## Already in PickleEngine (no work)
MERGE_WIDE (qsa merge one thread per dim), MLP_SEG (interleaved w13), LAZY_SAVE (snapshots only non-positional
state), DRAFT_ATTN_KV (dflash_swa_split_kernel), DRAFT_HEAD_SEEN (draft vocab + 512-token supplement),
cost-model draft-length controller (src/engine/speculation.h), thinking budget, gated fast prefill.

## Does not fit
Decode attention MT2/w2/MT2_LONG (QSA is sparse, already split-K), multi-stream rounds, paged 2D, image disk cache,
COPY_CAP, X15, stash-pool fixes.

## Plan (in order)
| # | Change | Where | Expected | Effort |
|---|---|---|---|---|
| 1 | PDL kill switch A/B (TF measured PDL on 5090 GEMV chains 1.3-12% slower) | src/kernels/pdl.cuh | decode -2..+5%, sign unknown | 2 h |
| 2 | Bench hygiene: displays asleep / LACT serve on both machines (TF: +12% decode with displays asleep) | bench/ | fair numbers | 1 h |
| 3 | Short-chunk prefill: smaller tiles / wave fill for tail chunks (TF INT8_TILES, PROMPT_SPLITK_ROWS) + A8 GR GEMMs behind PICKLE_FAST_PREFILL_MIN | linear/, moe_prefill.cu, gdn/prefill.cu, gr/gr.cu | agent-turn TTFT -10-25%, prefill +3-5% | 10-16 h |
| 4 | Multi-conversation host cache (KV + indexer + GDN + drafter ring), later a disk tier; today any prefix miss clears the session (engine.cpp:491) | src/engine, src/model/session.h | Fast Friend / subagent turns: 100k re-prefill ~6 s -> ~0.2 s | 15-20 h (+10 h disk) |
| 5 | DFlash2 tree verify inside width 8 (best-first tree from selector scores; TF D-drafter: true token in top-16 55% vs 28% on the chain) | speculative_round.cu, qsa verify mask, GDN replay | chat/prose +5-15% (estimate) | 40-60 h, high risk |
| 6 | Wide lookup rounds (16-32 rows) when prompt lookup is confident | speculation, non-graph verify | agent traffic, uncertain on MoE | 20-30 h |
| 7 | Drafter fine-tune on OpenUncensored (SpecForge offline: engine dumps ws.dflash_feat, reverse converter for the sglang artifact) | forward.cpp:353, runtime.cpp:355 | chat/prose toward stock level, if acceptance is the cause | 1.5-2 days |

## Status (2026-12-05, evening)
- Step 1 (PDL switch A/B): done, PDL on is ~6% faster on decode here; the switch stays, default on.
- Step 4 (multi-conversation cache): done and merged (`--conversation-cache-gib`, default 16).
- Step 7 (drafter fine-tune for the uncensored model): dropped, acceptance is the same as on the stock model.
- Open: step 3 (short-chunk prefill), 5 (tree verify), 6 (wide lookup rounds).
- Not in the original plan, done: see "Real-use speed" in PROGRESS.md (PLE table mapping, TCP_NODELAY, snapshot
  shortcuts, graph sets, eviction).
