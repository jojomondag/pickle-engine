# Cross-reference: wezgine (Wezter) vs pickle-engine — 2026-12-06 morning

Wezter forked our `8279d33` (exact-greedy, aidator re-baseline) as `wezgine-fast`
and stacked 13 perf commits on the same hardware class. Repo:
https://github.com/wezter96/wezgine (local clone `~/Work/wezgine`, added as
git remote `wezgine` here). His head-to-head on jarvis-linux (RTX 5090,
**stock 13801 MHz**), `bench/josef_bench.py`, median of 3, greedy:

| metric | pickle `8279d33` | wezgine | delta |
|---|---:|---:|---:|
| SVG | 1135.9 | 1256.1 | +10.6 % |
| CodeGen | 925.1 | 1083.6 | +17.1 % |
| LongCode | 909.8 | 1103.9 | +21.3 % |
| Chat | 587.5 | 630.2 | +7.3 % |
| Prose | 547.3 | 569.1 | +4.0 % |
| Prefill (16k cold) | 18990 | 24735 | **+30.3 %** |

Sampled mode (T=0.6, top_k=20): screened head adds **+2.9 … +15.4 %**
(Think 915.6 → 1057.0 tok/s). QA 20/20, Code 5/5 preserved.

## Per-lever verdicts

| # | wezgine lever | our overnight equivalent | verdict |
|---|---|---|---|
| 1 | **INT8-TC (m16n8k32) screened 2-bit proxy lm_head**, greedy AND sampled (-202…-212 µs/step T=1..8; Think +15.4 %) | iter11 screened **NVFP4** proxy — **dropped** (real 764→422, QA 12, code 0) | **ADOPT.** Different implementation: tile-16/group-64 2-bit + FP16 scales + exact FP8 stage-2 re-evaluation on the shortlist keeps QA 20/20. Our iter11 proxy lost quality; his does not. Biggest single decode lever on his side. `7b6e1b7` + `8b5be6a` + `cf55d55`, ~640 lines, gated `WEZGINE_SCREEN_LM_HEAD`. |
| 2 | **FP8 A8 prefill TCs** (missing Qwen4 K∈{256,512,2048,4096,8192} quantize instantiations + default on) + **kSnapshotInterval 4096→16384** | upstream PR#2 (FP8-A8 prefill) — **not taken** at sync; snapshots=16 | **ADOPT.** Prefill +30.3 % cold 16k, LongCode +21.3 %. Only +17 lines over existing infra (`a491b88`, `4a43aaa`, `145a93b`). We rejected upstream and he proved it. |
| 3 | **Fused gdn_gating into gdn.ab epilogue** (-30 launches/step, bit-exact) + hybrid inline gdn.ab at T=1, T≥7 (-60 aux barriers, T=8 4164 µs) | not tried | **ADOPT.** Small, bit-exact, pure launch-count win. `1b82677`, `ed7b98c`. |
| 4 | **Parallel 16-cand DFlash2 selector** (224 serial barriers → 14) + self-calibrating verify width (`CONF_GAMMA=1.25`) + suffix-lookup tail splice (>0.72 splice when tail conf <0.40) | iter13 per-round conf → verify width (**+8 % real, kept**); iter18 suffix lookup in DFlash (kept) | **PARTIAL OVERLAP.** Our conf controller stays; test his *parallel selector* and *splice thresholds* on top — different mechanisms, may stack. `2333144`, `1f141da`. |
| 5 | C5/C6/C7 schedules + MinBlocksPerSm=8 on moe_shared & gr_up | iter9 C5/C6/C7 for the T=4→5 cliff (bench-neutral) | **RETEST.** Overlapping ground; his adds MinBlocks=8 + new shapes (gr_up T=5 -51 µs). `43acb32`, `0bc39be`. |
| 6 | Drop redundant FP16 hi+lo split (ql/pl) on fast_prefill (T≥2048) | not tried | **ADOPT** (micro). `94f1276`. |

## Machine note

His box runs **stock 13801 MHz**; aidator/desktop are OC'd, so absolute
numbers differ — only the *ratios* transfer. Sanity: our desktop best row
(svg 1275, codegen 1047, prefill ~19300) sits next to his
"PickleEngine (Josef desktop, OC)" row (svg 1245, codegen 1028, prefill 19323).
Aidator's post-overnight best: svg 1268, codegen 1036, longcode 1084, chat 658,
prose 602, prefill 19981, **real 825.3** (real-settings decode, the overnight
goal). None of his numbers include the real-settings bench — his wins are
greedy + one sampled table; ours is the only one measured at real-use decode.

## Queue for the loop (ordered)

1. **Port lever 2** (A8 prefill + snapshot interval): smallest diff, biggest
   single gain (prefill), zero decode risk. Cherry-pick `a491b88` `145a93b`
   `4a43aaa` from remote `wezgine`; keep rule = prefill up, greedy within 3 %,
   real flat-or-better.
2. **Port lever 1** (INT8-TC screened lm_head, greedy first, then sampled):
   cherry-pick `7b6e1b7` `8b5be6a` `cf55d55`. Parity test: QA 20/20, code 5/5,
   top-20 agreement. This reverses our iter11 drop with a better implementation.
3. **Port lever 3** (gdn fuse + inline gdn.ab): `1b82677` `ed7b98c`, bit-exact.
4. **Test lever 4 deltas** (parallel selector, splice thresholds) on top of
   iter13's controller — do not replace it blindly.
5. **Retest lever 5** (MinBlocks=8 shapes) against our iter9 schedules.

Cherry-picks share the base commit, so most should apply clean; conflicts will
be in `forward.cpp` / `step_graph.cpp` where both sides edited.