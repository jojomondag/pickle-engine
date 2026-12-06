# Iteration 23 — next levers (Fable's plan, after auto-selector)

## Where we stand (best-aidator)
- qa 20, code 5, svg 1269, codegen 1133, longcode 1134, chat 687, prose 607, prefill 26088, real 859.2, real_mixed 1028.7.
- Every goal met except **SVG** (1269 vs 1278, inside noise). Prefill +49% over goal.
- Open targets: **real (sampled) decode** and **SVG**.

## Correction to the brief
The parallel 16-cand selector (lever 4) is NOT on by default — commit 3005562 set `PICKLE_DFLASH_PARALLEL_SEL=0` (serial). What lever 4 kept is `PICKLE_CONF_GAMMA=1.25`. Lever 5's MinBlocks=8 commits (e4da8f0, f6f93e3) are in main, never A/B'd on their own.

## Prioritised levers

| # | Lever | Why | Expected gain | Bench first | Effort / risk |
|---|---|---|---|---|---|
| 1 | **Auto selector:** parallel when greedy (T=0), serial when sampling | Desktop parallel gives svg 1275 vs 1197 serial, but collapses acceptance under sampling. Picking by mode takes the greedy win at no real-decode cost. Only lever that goes straight at SVG. | svg +3–6% (≥1278 plausible); real flat | aidator, then desktop | S / low. Dispatch switch, both paths exist. Mainly lifts bench numbers: :8090 samples. **DONE 4a21303** |
| 2 | **Fold shared expert into decode MoE launch** as extra `blockIdx.y` lane (llama.cpp #2) | Iter19: moe_down at per-SM BW cap on 128/170 SMs (nuniq~22). Shared expert can run on ~42 idle SMs instead of separate GEMV on aux stream with join. | −1–3% step time → +1–3% every decode metric | aidator | M / medium. Must stay bit-exact. Never tried. **IN FLIGHT** |
| 3 | **SpecWidthPolicy / YieldTable** (SEIS + SpecSearch cost model, queue #3) | Today confidence sets verify width. Choosing from measured tokens-per-ms table per (confidence bucket × width) targets throughput directly. Natural on top of gamma 1.25. | real +3–6% | aidator, judged on real_* + acceptance | M / medium. Specced, never built. **IN FLIGHT** |
| 4 | **Isolated A/B of MinBlocks=8** (lever 5) + bisect garbage build | Lever 5 went in bundled, never measured alone. 16:40 garbage build fixed by gating, not naming culprit (e0a44e3 in release-rejected.txt). | 0 to +1%, plus confidence | aidator | S / low. Pure hygiene. |
| 5 | **DRY / no-repeat penalty while thinking** (sampler rung r1) | 19% of recorded turns loop. Guard cuts loops but doesn't stop them starting; every looped token is wasted decode. | 0 on bench; fewer wasted tokens in real use | desktop, replaying loop_guard_corpus | S–M / medium. Changes output distribution; gate to thinking only, check QA/code. |
| 6 | **Draft-vocab subset / Q4 MTP head** (strata #36/37) | Makes draft step cheaper without touching verify. | real +1–3% if acceptance holds | aidator | M / medium-high. Iter12: shared degenerate draft argmax hurts acceptance; measure acceptance first. |
| 7 | **`p_min` early stop** (llama.cpp #3) | Not attractive: DFlash2 drafts whole block in parallel; iter13 + gamma controller already shrinks verify width on low confidence. Only pays on MTP path. | ≤1% | aidator | S / low. Do last. |

## Already tried — don't repeat
- GDN TC scan / BF16 hi-lo: iter7–8 dropped (prose −14.5%, acceptance fell). llama.cpp 3-term residual = parity fix iter9 proposed, never built. Low priority (prefill +49%).
- FP4 MoE prefill: iter6 dropped (codegen −9.6%). `PICKLE_MOE_FP4_TERMS=2` (basalt #30) free A/B but prefill-only.
- NVFP4 screened lm_head: dropped twice (iter12, 3005562). Stays off.
- moe_down tiling / PAR / G-split / prefetch: spent in iter19.
- C5/C6/C7 schedules: done in iter9, bench-neutral. Only new part of lever 5 = MinBlocks=8.
- Parallel selector under sampling: lost on desktop, equal on aidator (857.8 vs 859.2). Only lever 1's greedy-only use is new.
- Suffix lookup in DFlash (iter18) + FuseRows (iter10, 13): done.

## Verdict on levers 4+5
Keep both. Lever 4's part that's on (gamma 1.25) is a measured win (aidator real 859.2 vs 837.9), parallel selector correctly off under sampling. Lever 5 probably neutral or small gain, needs the one isolated A/B in lever 4 before calling it proven.

## Summary
1. Start with lever 1 (auto selector for SVG) — **DONE** — and lever 2 (shared-expert fusion for every decode metric). Then build SpecWidthPolicy for real decode.
2. Nothing needs reverting. Lever 5 and garbage-build culprit still need their own A/B and bisect on aidator.
