# Competitor-engine speed wins (deepseek agents, 2026-12-05)

Six read-only surveys of the competitor engines (Basalt, Strata, llama.cpp, upstream qwengine) plus
PickleEngine's own MoE/GDN/GR/lm_head T=8 stages, mapped onto the two remaining levers:
**(A)** a faster T=8 decode step, **(B)** higher SVG/codegen draft acceptance.

PickleEngine T=8 verify step = 4667 us (aidator). Stage us: moe_up 663, gdn_qkvz 604, moe_down 479,
gr_down 333x2, moe_shared 362, gdn_conv_rec_norm 338, lm_head 303. SVG acceptance ~71%, codegen ~57%.
The step moves ~2.3 GiB in 4.3 ms = ~620 GB/s of the ~1.79 TB/s bus: it is **latency/launch bound, not
bandwidth bound** (Strata's framing). Gains below are the refs' own estimates; bench before keeping.

## A. Faster T=8 decode step

### MoE (moe_up 663 + moe_down 479 + moe_shared 362 ~ 1500 us, the biggest block)
- `moe_up` is already ~1.25 TB/s (~70% of the bus) = saturated, ~0 us left there.
- `moe_down` runs at only ~0.6 TB/s (45%) — **the hole**. 128 CTAs < 170 SMs. Fix: TILE 16->8 (256 CTAs)
  or split K=512 in two halves. **-120..150 us**, risk med (FP32 partial combine).
- `cp.async` smem weight ring (reuse moe_prefill staging) instead of the 2-deep register Frag:
  **-30..80 us up, -60..110 us down**, risk low-med.
- FP4 tensor cores (m16n8k64) at width 8: `moe_up` is bandwidth-bound so 0-40 us; keep for prefill.
- `moe_shared` 362 us = 0.33 TB/s (4x off the rest); on the aux stream so <=70 us real; a width-8 FP8
  GEMV shape -> ~120 us serialized. Risk low.
- **Measure `nuniq` (unique experts/layer) first** (~12 inferred, not printed).
- Basalt `nvfp4_grouped_mma.cuh`/`moe_tile.cu`: int32 exact int8 sub-block dots on `mma.m16n8k16.s8` +
  `cp.async.bulk` TMA staging: -15-25% on the 1142 us = **+4-7%**, risk med (numerics).
- Basalt fused router (`moe_ffn.cu` top_k + `router.cu`, PDL): -1-2%, low risk.

### GDN (gdn_qkvz 604 + gdn_conv_rec_norm 338 + gdn_outproj ~ 1370 us, 32% of step, ~140 launches)
- `gdn_qkvz` = `linear_fp8` N=12288 K=2048 on a **SIMT** C8 kernel (no tensor cores): weight-streaming at
  ~70% of the roofline, ALUs idle. `gdn.ab` is a separate cuBLAS call = ~125 us pure launch latency.
- conv/rec/norm = 4 launches/layer x30; `recurrent_record` only 256 CTAs; latency/launch bound.
- Wins: (1) **fuse the 4 GDN launches into one cluster kernel** — Basalt `gdn_window.cu` does
  conv+SiLU+L2+gates+recurrence+out in one `__cluster_dims__(4,1,1)` launch (~40-80 us); Strata
  `megakernel_gdn.cu` one persistent kernel per block (**200-400 us = 5-9%**), risk high (bit-exactness).
  (2) kill the cuBLAS `ab` call: **-75..100 us**. (3) `qkvz` deeper stream / A16 K-split Tile8 MMA:
  604->~490 (~100 us), risk (MMA breaks the T<=8 bit-exact property verify depends on). (4) recurrent
  parallelism 8 tiles -> 32 one-warp CTAs + write full-width state so `gdn_fold` is skipped when
  commit==8: **-60..100 us**.
- Strata cheap fusions (`fused_gdn.cu`): conv+SiLU+L2 in one, `gdn_ab` softplus/sigmoid epilogue,
  `gdn_step_norm`: **60-150 us**, low risk.

### GR (gr_down 333x2 = 666 us) + lm_head 303 us
- `gr_down` FuseRows 8->4 at T=7/8: 64 clusters/256 CTAs instead of 128. **-250 us**, low risk
  (dispatch line only; T=1..2 already use it).
- `gr_up` C8 retune (8 warps x 8 rows/CTA, MinBlocks 8): **-80..150 us**, low risk.
- Fuse GR down+up per GR for T<=8 (drop the 164 KB Xn store+read + one launch x80): **-150..250 us**,
  risk med (new kernel, parity test).
- **`gr_read` A8 lever is PREFILL ONLY**: weights stay E4M3; the T=8 GR stages are weight/latency bound
  (18% HBM) so A8 gives nothing; forcing A8 disables the fused `gr_norm_down`. Leave decode alone.
- `lm_head` 303 us = 94% HBM peak; only bytes help. **Screened 2-bit proxy head** (Basalt
  `q80_screen.cu`): screen 127 MB -> **save ~190 us = +4.5%**, exact for top-20. Risk low. NVFP4 lm_head
  -150 us but that is exactly the iter6/8 acceptance trap; A/B the spec rate first.

### Dense GEMM tile cliff (T=5..7 round up to TokenTile=8)
- llama.cpp instantiates `mul_mat_vec_q` for `ncols_dst` = 1..8 and switches (`mmvq.cu:1305`): T=5 does
  5/8 of the MACs. Per-(type,T) launch-shape tables (`calc_nwarps`/`calc_rows_per_block`).
- `mmq-few.cu`: 8-column groups, per-type `min_ncols` (NVFP4 7, F8_E4M3 2 on the 5090) — FP8 few-row MMA
  already beats SIMT at 2-4 columns on the same card; PickleEngine's FP8 dense path starts MMA at 5 and
  may be leaving 20-40%.
- CUDA graph that **updates, not recaptures** (`cudaGraphExecUpdate`) + PDL: 50-200 us/step.
- Split-K when the grid is under-filled (stream-k fixup): 10-15% at T<=8.

## B. Higher SVG/codegen acceptance (speculation)

- **Per-draft confidence -> power-calibrate -> choose width** (Strata `ink_5090_draft_policy.cuh`
  `pc = rc^(conf_pow*cal_alpha)`; Basalt `draft_policy.hpp`). PickleEngine `head.h` has
  `DraftDistribution.n == 0` at temp <= 0 = *no* per-draft chance, only stale per-position EMAs. Emit
  top-1 prob always (one float/row, free). Prose at 13-20% marginal acceptance makes width 7 pure waste;
  width 2-3 -> ~1.4x tok/s there, codegen unchanged.
- **Selector lattice for the block's top-k** instead of per-row argmax (llama.cpp
  `common/speculative.cpp` `selector_top_k`): +3-8 pts acceptance (Strata measured 52.8->59.9%, +9%
  tok/s with coupled/Gumbel drafting).
- **Splice the suffix lookup into the block window** (Strata mid-chain splice; Basalt hybrid extension).
  PickleEngine's lookup is OFF in DFlash mode (`engine.cpp:657`). SVG/code quoting rounds commit 2-6
  extra tokens.
- **Zero-draft round + cooldown on lookup** (Strata `try_root_pld`; qwengine `PromptLookup::confident`
  0.96): skip the 1.2-2.4 ms draft launch on quote-heavy rounds, ~5-15% there.
- **Weighted, non-stale acceptance updates** (qwengine `speculation.h` weight 10->50, x0.99 decay): width
  falls to 2-3 within a few rounds instead of being held at 7.
- Basalt drafter: **branches + tree verify** (`mtp/branches.cpp` `tree_mask`) up to +5-10% tokens/round;
  weight prefetch on a side stream 1-2%.

## Upstream qwengine verdict
PickleEngine is a **strict superset** — `diff -rq` shows zero upstream-only files; every differing file is
additive or a measured replacement. No dropped kernel. The remaining upstream deltas are three conscious
measured trades (spec width, norm warps, PDL). One open item: **re-measure `kBlockStepShape` on the
desktop GPU** (it is aidator-tuned, 0.625..1.0; the desktop T=8/T=4 ratio differs) — maybe 2-4% on
chat/prose.