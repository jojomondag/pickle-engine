# PickleEngine research notes

Goal: one engine for Qwen4-35B-A3B on an RTX 5090 that has the best of every engine we measured:
qwengine's code/SVG decode, Basalt's prefill and prose speed, and the best ideas from Strata and llama.cpp.

## Measured on this RTX 5090 (2026-12-05, greedy, single stream, LACT "serve" memory profile)

Speeds in tok/s. Same prompts for every row (bench/bench.py). Refusals: XSTest 250 safe prompts, thinking off.

| Engine | Model | SVG | Code gen | Chat | Prose | Prefill | QA | Code | Refused |
|---|---|---|---|---|---|---|---|---|---|
| Basalt | Stock | 953 | 792 | 467 | 401 | 17,346 | 20/20 | 4/5 | 43 |
| Basalt | Kitani | 958 | 790 | 436 | 402 | 17,447 | 19/20 | 4/5 | 6 |
| Basalt | OpenUncensored | 896 | 738 | 431 | 396 | 16,992 | 20/20 | 4/5 | 0 |
| qwengine | satellitedown | 1,176 | 947 | 478 | 413 | 13,083 | 20/20 | 5/5 | 3 |
| qwengine | Stock | 1,123 | 992 | 501 | 305 | 12,687 | 20/20 | 5/5 | 48 |
| qwengine | Kitani | 1,247 | 1,017 | 465 | 239 | 12,857 | 20/20 | 5/5 | - |
| qwengine | OpenUncensored | **1,278** | **1,034** | 407 | 304 | 11,873 | 20/20 | 5/5 | **0** |

From the internet (not measured here): llama.cpp Q4 GGUF ~140-250 decode, ~4-6.4k prefill;
Strata 0.2.26-27 ~250-450 decode, ~1.1-2.1k prefill.

## Best value per metric = the target

| Metric | Best | Where |
|---|---|---|
| SVG | 1,278 | qwengine + OpenUncensored |
| Code gen | 1,034 | qwengine + OpenUncensored |
| Chat | 501 | qwengine + stock (Basalt 467-480) |
| Prose | 413 | qwengine + satellitedown (Basalt ~400) |
| Prefill | 17,447 | Basalt (qwengine ~12-13k) |

## Known differences to investigate

- Prefill: Basalt ~17k vs qwengine ~12-13k tok/s. Compare their prefill paths (chunk size, GEMM kernels for
  NVFP4 experts at large T, attention/DeltaNet chunked scan, PLE gather). Basalt source: ~/Work/basalt-test/src.
- Prose/chat: Basalt decodes prose ~30% faster than qwengine with OpenUncensored. Likely speculation policy
  (DFlash2 vs MTP choice per step, draft length, acceptance-aware switching) and T=1 step latency.
- qwengine wins structured output (SVG/code): DFlash2 block drafting + prompt lookup, CUDA graphs T=1..8.
- Drafter acceptance per pack differs (OpenUncensored lower on chat/prose): a drafter tuned on the edited model,
  or adaptive draft length, may recover it.
- Strata: GGUF, MTP, looped transformer; llama.cpp: mature kernels, flash attention. Mine them for ideas only.

## Sources
- qwengine (base of PickleEngine, Apache-2.0): https://github.com/satellitedown/qwengine
- Basalt (MIT): https://github.com/jesdga95/basalt, local checkout ~/Work/basalt-test/src
- Strata: https://github.com/Niko1221/Strata ; llama.cpp: https://github.com/ggml-org/llama.cpp

## Machine 2 baseline (aidator, RTX 5090, no LACT profile)
svg 1287, codegen 1054, chat 460, prose 406, prefill 14889, QA 20/20, code 5/5. Benchmarks now run there by default (bench/pickle-bench).

## Prefill root cause (iteration 4 profiler, aidator, 16034 tok, 4 chunks)

PICKLE_PREFILL_PROFILE=1 CUDA-event breakdown of the 1.11 s prefill (first "chunk" is a ~53 ms warmup, excluded):

| Cost | % prefill | Root cause vs Basalt | Candidate fix |
|---|---|---|---|
| moe_experts | 23.6% | NVFP4 decoded on the fly -> BF16, m16n8k16 BF16 MMA | W4A4 FP4 tensor cores (Basalt moe_fp4.cu), ~600 us expected |
| gdn_recur | 17.7% | FP32 scalar FMA scan, no tensor cores, 236 MB workspace | tensor-core scan (Basalt gdn_prompt.cu); needs parity check |
| qsa_attn | 12.1% | not yet studied | - |
| gr_read | 11.0% | GR GEMMs at 65-69% of peak | A8 for GR GEMMs (~2 lines) |
| gdn_gemm_qkvz | 10.6% | - | - |
| gdn_out | 6.7% | gdn_out_norm = 131072 single-warp CTAs | kNormWarps 1->16 (DONE, +2% prefill) |

Steady-state per-chunk per-layer: GDN attn ~3450 us (recur ~1670, qkvz ~990, out ~628), gr_read ~730 us,
moe ~1980 us (experts ~1642, shared ~197, router ~102). Chunk size is NOT the gap: Basalt also uses kChunk = 4096
(src/dense/internal.hpp:31). The gap is in the kernels.

Landed (iteration 4): kNormWarps 1->16 in src/kernels/gdn/norm.cu. prefill 14889 -> 15250 (+2.4%), prose 406 -> 427,
chat 460 -> 474. The gdn_out mark split (gdn_out_norm vs gdn_out_gemm, verified with the profiler on aidator) shows
the norm is now ~43 us/layer-chunk (~0.5% of prefill) while the out-projection GEMM is ~498 us (~5.4%): the GEMM, not
the norm, is the remaining gdn_out cost, so a future gdn_out pass should target the dense out-projection.
Basalt reference paths: src/dense/forward.cpp (chunk_gdn ~608, moe_apply ~336),
src/kernels/cuda/gdn_prompt.cu, src/models/qwen4exp/prefill/gdn.cpp, include/basalt/kernels/gdn_prompt.hpp.

## MoE FP4 prefill (iteration 6, dropped)

W4A4 FP4 tensor cores for the MoE experts (m16n8k64, Basalt's moe_fp4.cu) on the prefill path:
prefill 15250 -> 17057 (+11.8%), the biggest single prefill lever found so far. But svg 1268 -> 1222
(-3.6%) and codegen 1040 -> 940 (-9.6%), so it was dropped.

The regression is NOT the decode path (unchanged): the FP4 prefill changes the numerics, which changes the
speculative-decoding acceptance rate (codegen spec 934/1853 = 50.4% vs 959/1673 = 57.3%), which slows the
decode-dominated svg/codegen. The svg/codegen are stable run-to-run (1268 vs 1267), so this is a real effect.

Durable facts for a retry:
- The hardware fragment layout for m16n8k64 .e2m1 and the plane repack permutation are verified in
  test/fp4_layout_test.cu (sequential activation plane + swizzled smem write, matching Basalt's quantize()
  non-TOKENS path). All four tests PASS.
- The weight plane is assembled in smem (no global repack), so decode keeps sharing the weight arrays.
- Single-pass A4 quantization: per-row FP32 scale g=amax/(6*448) + per-16 UE4M3 block scale, the per-row
  scale folded into the epilogue. The CPU oracle reproduces the quantization math but not the hardware
  cvt.rn.satfinite.e2m1 tie-breaking, so the FP4 prefill tolerance is 6e-2 (the activation quantization
  adds ~1-4.5% relative RMSE on white-noise inputs).
- The branch iter6-moe-fp4 (commits f10f2bd + bed6cb4 + 2ec7297) stays for a retry; main is untouched.
- A retry should recover the spec acceptance: the FP4 numerics change the draft-model agreement. Either
  tune the spec policy for the FP4 numerics, or accept the prefill win and re-measure the spec effect.

## Iteration 8: GDN prefill on tensor cores (Basalt's gdn_prompt design) — dropped

`gdn_recur` (17.7% of prefill) replaced with Basalt's tensor-core chunked scan: CK=16 chunks,
gdn_prepare_tc_kernel (grid chunks x HV) builds the L2-normalized BF16 q/k packet + (I+L)^-1 diag(beta)
WY solve + decayed q.k on m16n8k16 BF16 / m16n8k8 TF32 MMA; gdn_chunk_tc_kernel (64 CTAs = HV x S/DV)
carries the FP32 [key][value] state stripe in registers across all chunks (2-deep cp.async). Adapted from
Basalt src/kernels/cuda/gdn_prompt.cu: qh = head/2 (qwengine grouping), global state stays [head][v][k]
(transposed into the register stripe on load/store), conv_out BF16, output BF16 to core. FP32 scan kept
behind PICKLE_GDN_SCAN=fp32; gdn_prefill_ex(..., bool fp32) + tests/test_gdn.cu parity test.

Result (bench iter8-gdn-tc vs best-aidator = iter4-normwarps): prefill 15250 -> 17918 (+17.5%, TARGET
17447 MET), but svg 1268 -> 1201 (-5.3%), codegen 1040 -> 987 (-5.1%), prose 427 -> 365 (-14.5%), chat
474 -> 470. QA 20/20, code 5/5. Dropped (rule: another metric >3% worse), branch iter7-gdn-tc kept.

Durable facts:
- Parity TC vs FP32 scan: core rel RMSE 0.38-0.43%, state rel RMSE 0.23-0.31%. The q/k BF16 rounding
  dominates; milder than iteration 6's FP4 (1-4.5%).
- Same failure mode as iteration 6: the prefill numerics reach the DFlash2 draft through the prefill GR
  mix and the verify logits. Spec acceptance (long runs): svg 71.5% -> 66.7%, codegen 57.3% -> 52.9%;
  prose drafts much less (6712 vs 9701) at a similar ~13% rate. The decode kernels are unchanged.
- Q S -> TF32 (state truncated to 10 bits instead of BF16's 8) moved the core RMSE only 0.40% -> 0.35%:
  the state products are NOT the lever; the q/k BF16 rounding is. A retry needs FP32 q/k (no BF16
  rounding) = a QkChunk layout rewrite (square-block swizzle, ldmatrix.x4 one-float-per-register as
  Basalt's matrix_delta does for the solve/mqk).
- By absolute shortfall iter8 is much closer to the goal (prefill was -2197, now +471; total shortfall
  2234 -> 203), but by targets-met iter4 meets 2/5 and iter8 only 1/5, and the rule is explicit.
- The TC scan is the only prefill lever that reaches 17447 (gr_read A8 +3-5%, out-projection GEMM ~5.4%,
  FP4 MoE +11.8% but below target). So the GDN prefill lever is worth one more shot with FP32 q/k.

## Iteration 9: the T=5..7 decode-width cliff and the C5/C6/C7 fix
The FP8 A16 dense GEMMs dispatch C4 (TokenTile=4) for T<=4 and C8 (TokenTile=8) for T<=8, so T=5..7 round
up to the 8-token tile and pay for 8-token work. Adding C5/C6/C7 (TokenTile 5/6/7) to k2048_store.cuh and
wiring tokens==5/6/7 removes the cliff for the k2048_store shapes (gdn_qkvz, qsa.qkv, ple.key, ple.value,
mtp.fc_*); it is bit-exact (identical per-token FP32 arithmetic across T<=8). The K-split shapes
(gdn_outproj) and the other SIMT shapes still cliff at T=5. MinBlocksPerSm follows the C4(4)/C8(2) rule
MinBlocksPerSm*TokenTile~16: C5=3, C6=2, C7=2.
SVG width distribution: PICKLE_SPEC_STATS=1 shows SVG verifies width 7 (T=8) in 251/252 rounds, acceptance
~71% (1244/1757 drafts), 113/251 rounds accept all 7. So SVG is a T=8 step; the T=5..7 cliff is irrelevant
to it.

## Iteration 9 (cont.): the [2048,4096] GR-write shape (gdn.out/qsa.o)
The gdn_outproj and qsa_oproj are the [2048,4096] shape (n2048_k4096.cu, kKind=GrWrite), which uses the
same Fp8SimtSchedule C4/C8 dispatch (with KSplit=4). Adding C5/C6/C7 (TokenTile 5/6/7, KSplit=4,
MinBlocksPerSm=2) reduces the gdn_outproj cliff from 48 to 19 us and the qsa_oproj cliff from 19 to 5 us at
T=5. The remaining increase is the natural 4->5 token cost (memory-bound, sub-linear).

## Iteration 10: gr_down FuseRows is a wash for SVG; the T=8 critical path is not gr_down
gr_norm_down at T=7,8 ran FuseRows=8 -> 32 clusters x4 = 128 CTAs on 170 SMs. Switching T=7,8 to FuseRows=4
(64 clusters x4 = 256 CTAs) is bit-exact (test rel_rmse=0 vs the unfused reference at T=4,7,8) but the bench is
neutral (svg 1273->1273). Back-to-back profiler A/B (aidator): serialized gr_down went UP (attn 334->368, mlp
333->366 = +67 us total) — FuseRows=4 is slower per kernel — yet the wall-clock step fell slightly (T=8 4175->4162
= -14 us, T=7 3965->3923 = -42 us), because the 256 CTAs overlap better with the other stages. So gr_down is NOT
on the T=8 critical path: it overlaps, and its serialized cost is not what limits SVG. Kept as a tiny real win,
best-aidator unchanged.
T=8 serialized stage map (aidator, iters=5, this build): moe_up 645 (11.4%, ~70% of bus = saturated, ~0 left),
gdn_qkvz 579 (10.2%, A16 K-split MMA ~-100 but breaks the T<=8 bit-exact property verify depends on), moe_down 473
(8.3%, ~45% of bus -> TILE 16->8 = -120..150, med risk), gr_down 366x2 (wash), moe_shared 362, gdn_conv_rec_norm
333, gdn_outproj 301, lm_head 289 (screened 2-bit head ~-190, exact for top-20, low risk). SVG acceptance ~71%.
Conclusion: to clear SVG 1278 the levers are lm_head screening (cheap), moe_down tiling (medium), or raising
acceptance; gr_down FuseRows and the T=5..7 cliff are spent.

## Upstream review 2026-12-06 (qwengine main, PRs, forks)
65 DeepSeek agents read everything outside PickleEngine: upstream main after the fork point 29f025d (3 commits),
PR #1 (vision), PR #2 (DGX Spark) and the forks w3joe, joeldeteves, josh4364, patp, SSHdotCodes, Franzferdinan51.
The fork snapshot is exact (src tree of 01c9235 == 29f025d), so nothing from before the fork is missing.
Taken (merged to main), from upstream 23473b2:
- zero-CUB sampler (sampling.cu, sampling_device.cuh, speculative_round.cu; untouched here since the fork):
  64+1 blocks per column instead of 485+20 and no multi-CTA barrier; same sort keys, same draws. Upstream claims
  +27-45% on short sampled decode; on aidator it is bench-neutral (svg 1272, codegen 1053, chat 614, prose 547,
  prefill 20061 vs best 1273/1053/615/548/20163), and the bench does run the sampled kernel (see next point).
- warmup_graphs: graphs for both sets and all widths captured at startup, not inside the first request.
- exact greedy (merged second, on purpose): an explicit temperature 0 inherited the non-thinking
  presence_penalty 1.5, so "greedy" was a penalised argmax and never used the raw-greedy graphs. bench.py sends
  temperature 0, so the fix changes what every bench prompt generates: svg 1272 -> 1206 (-5.2%), codegen
  1053 -> 1022 (-2.9%), longcode 1003 -> 1056, chat 614 -> 655 (+6.7%), prose 547 -> 592 (+8.2%), QA 20/20,
  code 5/5. This is a different output, not a slower engine, so it is not a >3% regression in the loop's sense:
  results/best-aidator.json was re-baselined to these numbers (tag upstream-sync). results/best.json (desktop)
  is from before the fix: re-measure it before comparing greedy numbers on the desktop. Fast Friend
  (temperature 0.7) is not affected.
Not taken, with the reason:
- PLE in VRAM (23473b2): needs ~21 GiB free after the weights; a 32 GB card has ~11. Its parallel host gather
  is ~1% prefill; the cold-prefill win is page faults, which the prefault thread already fixed.
- dynamic SM count (23473b2): max(128, 170-42) = 128 on a 5090 = our constant.
- dual graph banks (23473b2): already here (one set per mode).
- PR #2 FP8 A8 prefill (QWENGINE_FP8_A8_MIN_TOKENS): the known +3-5% prefill lever, at a KLD cost (0.049 vs
  0.034) that feeds spec acceptance. Its fp8_a8.cu K cases fix a latent "unsupported K" throw on a path nothing
  selects today. The rest of PR #2 is aarch64/GB10.
- PR #1 vision: a feature (+10k lines, ~852 MiB VRAM), no text-path fix.
- josh4364 1f14a12 (re-probe DFlash2 after a plain-decode fallback): their bug, not ours; speculation.cpp
  always offers at least one draft in block mode. Its host-RAM KV paging and w3joe's expert offload answer OOM
  on smaller cards. joeldeteves's branchless codecs are the Ampere fallback and are not compiled on sm_120.
- mac-port (MLX, Python): no idea our speculation lacks.
- upstream 8d8d559 pins a v2 abliterated checkpoint (KLD 0.0289 -> 0.0082, same layout, shards 2+3 re-baked):
  a quality option for the stock-abliterated model, no engine change; we serve a different checkpoint.
Watch: `qwengine-watch` (user timer, daily) reviews new upstream/fork commits; reports in
~/.local/state/qwengine-watch/reports/.

## Context beyond 256K: RAM tier for the KV cache, and what really limits it (2026-12-06, user request)

The user runs Fast Friend at `--ctx 262144 --kv k8v8` and wants up to the model's 1,048,576 (config
`max_position_embeddings`) by keeping old KV in host RAM (125 GB, ~84 free). Measured by Claude on both 5090s;
raw output in `tools/ramkv/results-2026-12-06.txt`, tools in `tools/ramkv/`.

Facts:
- 10 QSA caches, 1032 B/token/layer at k8v8 -> 10.3 KB/token: 262K = 2.5 GiB (VRAM today), 1M = 9.6 GiB (does not
  fit in VRAM next to the 26 GiB process). Block keys (64 B/token/layer) must stay in VRAM: 0.61 GiB at 1M.
- The engine already runs at `--ctx 524288 --kv k8v4` entirely in VRAM (state 4.32 GiB): works, dummy tokens only.
- A kernel can read mapped pinned host memory directly (`core/host_memory.h`, same as the PLE table) inside the
  captured graph, no host round trip: 40-50 GB/s for 1 KiB chunks (2 MiB in 50 us vs 7 us from VRAM). Even a few
  CTAs walking sequentially get 0.4-1.7 us per round. Writes to RAM: 37-40 GB/s. Pinning 12 GiB: 2.6 s once.
- `attention.cu` reaches the cache only through `paged_kv_physical_page(p)` (identity today): the hook for a page
  or block table.
- Selections (two 190K-token coding prompts, 1500 new tokens, real settings, eager mode): 22-32% of selected blocks
  are > 128K tokens back, only 16-22% within 2K; a layer's block set is 54-57% the same as the step before;
  within a T-wide verify step the T queries share ~47% of their blocks. In 1500 tokens 54-66% of ALL old blocks
  were selected at least once, so a recent-window-only design does not work and page-sized (64-token) caching
  drags nearly everything into VRAM.
- Simulated RAM tier, oldest 2/3 of the context "in RAM" (hot window 64K), cost at 45 GB/s per step (10 layers):
  no cache 670-720 us mean; LRU of 4-token blocks 0.3 GiB: 44-68 us mean, 130-200 us p99; 1.3 GiB: 13-23 us mean,
  50-100 us p99 (floor = first-touch blocks, 140-250 per step). So ~0.3-0.5% of a 4.2-4.7 ms step, bit-exact.
  The hit rate at a real 1M (old region 6x larger) is an extrapolation.
- THE REAL LIMIT is block scoring/selection, not RAM. `qwengine-profile` on aidator, T=8 step / `08_qsa_score_attn_x10`:
  pos 60K 4193 / 391 us; 250K 4623 / 887 us (k8v8) and 4668 / 971 us (k8v4, ctx 524288); 500K 5829 / 2060 us.
  Slope 2.6 us per 1K tokens below 256K, 4.5 us above (indexer.cu: "full radix-select fallback ... always when
  nb > 65536"). Extrapolated 1M: ~8.0 ms per T=8 step (-42% speed). Cost follows the position, not the capacity.
  This also costs today's sessions: +10% step time at 250K vs 60K (about +3% at the user's usual ~110K, interpolated).
  Estimate (not measured): scoring reads 64 B/token/layer of keys, 121 MB per step at 190K blocks x 10 layers in
  ~500 us = ~240 GB/s, far under the card's memory bandwidth, so an exact faster scorer should exist (FP8 keys,
  better grid/threshold sampling, a non-fallback select above 65536 blocks).

Proposed design (not built): newest ~128K tokens in VRAM as now; every completed 64-token page also written to a
pinned mapped host region; per-layer block table + LRU block cache in VRAM (~1.3 GiB total); after top-k a
parallel gather kernel copies missing blocks RAM -> cache inside the graph, then attention reads only VRAM.
Prior art: Spin (arXiv 2604.26837) does nearly this; InfiniGen (OSDI 24) speculates and skips misses (not exact).

How to re-measure: `git apply tools/ramkv/sel_dump.patch`, build, `python3 tools/ramkv/make_workloads.py`, run
`qwengine --no-cuda-graph` with `QW_SEL_DUMP=out.bin` (see `tools/ramkv/run_all.sh`), then
`uv run --with numpy python tools/ramkv/analyze_selections.py out.bin`. Step cost by depth:
`qwengine-profile --ctx 524288 --kv4 --pos 500000 --iters 3` (flags added 2026-12-06). All on aidator.

## Screened NVFP4 proxy lm_head: a greedy-bench mirage (2026-12-06, iteration 12)

The screened lm_head (iter11-lm-screen: 287 MB NVFP4 proxy GEMM + candidate window + exact FP8 rescore,
replacing the 485 MiB FP8 head at decode widths) looked like a big win on the greedy bench — svg 1206 -> ~1800,
codegen/chat/prose all up — and broke quality (code 5/5 -> 0/5, QA 20 -> 12-19). The real-settings bench built
this iteration (sampling + thinking, the way Fast Friend runs) resolved it:

- **The greedy tok/s inflation is a shared-bias artifact.** Drafter AND verifier both read the screened head, so
  both land on the same perturbed argmax; spec acceptance inflates 71% -> ~98% and more tokens clear per step.
  Under sampling+thinking that agreement disappears: acceptance falls to ~23-35% (vs ~40-47% screen-off) and
  decode falls to 390-534 tok/s (vs 617-893). Real geomean 764.7 -> 422.0 (-45%).
- **The screen is fundamentally approximate.** Its rescore is scalar E4M3-decode + FP32 FMA (~1e-3 off the
  production tensor-core FP8 GEMM), so near-ties flip the argmax — the same failure mode as the FP4 MoE prefill
  (iter6) and the tensor-core GDN scan (iter8). A parity test on a synthetic head passes (argmax 100%, top-20
  98.3%) because the synthetic head is well-separated; the real 248k head is peaked and near-tie rich.
- **Lesson: judge decode levers on the real-settings bench, not greedy.** The greedy bench is temp-0 and
  hypersensitive to argmax flips; Fast Friend samples. A lever that wins greedy and loses real is a drop.
- **A retry would need exactness, not a wider window.** The candidate window + clamp (nextafterf separation) do
  not recover the argmax; only making the rescore match the production tensor-core arithmetic (or gathering the
  candidate rows and running them through the FP8 GEMM) could. The branch stays for that.

Real-settings baseline now in results/best-aidator.json: real 764.7 (chat 647 / code 781 / mixed 884), tag
iter12-realbench. This is the keep criterion for every lever after it.

## gr_down FuseRows retest under real settings: a wash, lever done (2026-12-06, iteration 13)

iter10's FuseRows 8->4 at T=7,8 was kept on a profiler wall-clock win (-14..-42 us) but bench-neutral.
Retested under the real-settings criterion via env gate `PICKLE_GR_FUSEROWS=8` (one build, three aidator
benches: results/bench-iter13-fr4/fr8/fr8b.json):

- **real (primary): wash.** 764.1 (fr4) vs 763.0 / 762.7 (fr8) — inside the <1% noise floor.
- **fr8 reproducibly +1.6-1.7% on greedy chat/prose** (645->655, 581->591, identical on both runs):
  chat/prose DO hit T=7,8 verify rounds (width-7 rounds before the controller narrows), so T=7,8 kernel
  tuning moves them. fr8's packed-BF16 fast path (uint4, half the L2 X traffic) wins there.
- **fr4 wins the two miss metrics**: svg 1210 vs 1205/1208, codegen 1024 vs 1020, longcode 1059 vs 1053.
- Chat/prose are far over target (655/501, 591/413); svg/codegen are the misses. Keep 4.

VERDICT: lever DONE, keep FuseRows=4; the gate stays for future A/Bs. Do not retest again.

## Per-round draft confidence: the night's biggest decode win (2026-12-06, iteration 13)

DFlash2's candidate selector already computes each slot's selected-token probability (the 16-way
softmax's drawn token, or top-1 at T=1). Feeding those per-round confidences to the speculation
controller as `a_i = clamp(mtp_accept_[i] * conf_i / conf_ema_[i], 0.02, 0.98)` (conf_ema = per-slot
EMA alpha 0.05, warmup 4 rounds) and choosing the verify width from them gave, on aidator:

- **real-settings decode 764 -> 824.5 tok/s (+8.0%)** (real_chat 647->706, real_code 781->835,
  real_mixed 884->951) — the first lever to move the primary criterion beyond the <1% noise floor.
- **svg 1210 -> 1266/1278 (99.1%), codegen 1023 -> 1033/1034 (MET)**, longcode +3.2%, chat/prose +1-2%.
- QA 20/20, code 5/5; greedy output BIT-IDENTICAL (CLI parity: same 200 tokens in 59 rounds instead
  of 66 — the widths change, the committed greedy sequence does not).
- Gate PICKLE_ROUND_CONF (default on; =0 restores the running-average behaviour).

Why it works: the running per-position averages adapt over dozens of rounds; the drafter's own
confidence says THIS round's trailing drafts are weak. Narrowing then costs a cheaper step
(kBlockStepShape: width 5 costs 0.865 of width 8) and the accepted/drafted ratio climbs
(svg/codegen keep the full width only when confidences earn it). Lesson: the controller's missing
signal was round-specific, not workload-level — per-round draft confidence is a lever the running
estimates cannot express.

Data path to remember: selector prob -> StepOutDev.draft_conf (rides the existing step_copy to mapped
host) -> StepResult.draft_conf -> engine.cpp -> decide(..., block_conf). Six small edits, no new
buffers, graph-safe.

## QSA block select at depth: the speedup is real, the per-warp cap is the parity trap (2026-12-06, iteration 14)

The QSA indexer's block select was the long-context limit: the radix-select fallback ran on 100% of
calls at 500K context, every time from per-warp compaction overflow (each warp could hold only 256
candidate slots, so clustered high scores overflowed a segment). Two fixes, measured on aidator:

- **kBitmapWords 2048 -> 8192** — the common bitmap path now covers nb <= 262144 (1M tokens), so deep
  contexts stay on the fast path instead of the full radix fallback.
- **Drop the per-warp 256-slot cap** — one shared-atomic candidate counter (SelectShared.cand_count)
  hands out slots, so any clustering fits. Select 250K 770 -> 209 us, 500K ~1507 -> 640 us (-58%);
  T=8 verify @500K 5828 -> 4649 us/step (-20%); fallback share 100% -> ~9%.

Two traps that cost most of the iteration:

1. **The score workspace is only min(tokens, kQueryChunk)=256 rows.** Splitting score and select into
   two passes (to time them) silently broke parity: every subchunk past the first overwrote rows
   0..255 before any select ran, so all selects read the LAST subchunk's scores. Score+select must
   interleave per query subchunk (the baseline's structure). Prefill parity came back the moment it did.
2. **The per-warp cap is also the parity anchor.** The baseline's common path requires `!overflow`
   with overflow = any warp_count > 256; the uncapped global array never overflows per-warp. So at deep
   verify the baseline takes the radix-over-every-score FALLBACK and the new code takes the COMMON path
   — different selections at the boundary, cascading into longcode -5.3%. A deterministic (ballot +
   prefix-sum) compaction to make the candidate order reproducible did not fix it and cost +7% on the
   select, so it was reverted.

Lesson: the fast select is a genuine depth win, but "exactly-but-faster" needs the verify path
reconciled — give the common path the baseline's per-warp-overflow fallback decision (or prove the
common selection equals the fallback's at the boundary) before merging. And: a shared workspace reused
across subchunks forces producer and consumer to interleave, not pipeline.

Status: WIP on iter14-sel-exact (89f88b9), not merged (real -2..-4.4%, longcode -5.3%).

## QSA select at shallow depth: bound every loop by the real work (2026-12-06, iteration 15)

The iter14 regression (longcode -6%, prefill -2.5%) was NOT the interleave fix (score_topk already
interleaved exactly like the baseline — no PDL-overlap loss) and NOT the atomics. It was fixed cost the
new common path pays at EVERY depth, proportionally worst at shallow depth (the bench's regime: longcode
~4K context -> nb~1000-1500, above kTopBlocks=512 but far under 256K):

- the radix visit walked all kCandidates=4096 slots — 8 ballot iterations per thread no matter whether the
  candidate set was ~512 or 4096. Bound: `base < candidates`. `candidates` is read from shared memory, so
  every thread still runs the same iteration count (the ballot/match_any collectives need exactly that).
  Padding slots carry valid=false, so the histogram is unchanged.
- the bitmap clear wrote all 8192 words (16 stores/thread; the baseline's 2048-word bitmap cost 4). Bits are
  only ever set for block ids < nb -> clear only the first (nb+31)/32 words.
- the emission scan walked 16 words/thread (baseline 4). Same bound: each thread walks
  clamp(words_needed - thread*16, 0, 16) words; threads beyond words_needed contribute zero bits to the
  warp scan, which is unaffected.

Measured (aidator): select x10 @60K 168.0 us vs baseline 186.3 (-9.8%), @250K ~215 vs 770.2 (iter14's 209,
within noise); bench longcode -6% -> -0.7% (1082/1084 vs 1091, two runs), prefill -2.5% -> -0.9%, real flat
(824.1 vs 824.5; run 1's 793.8 is the known ~4% same-build spread). Parity: prefill records bit-identical,
decode/verify diffs 880 vs 1070-1080 same-build self-noise. KEPT, merged.

Lesson: when a kernel grows a bigger workspace (bitmap 2048->8192 words), every loop over that workspace
becomes fixed cost at shallow depth — bound each loop by the depth-proportional bound (nb, candidates)
before blaming the structural changes. The uniformity requirement ("same iteration count on every lane")
is satisfiable from shared-memory scalars: candidates, words_needed are uniform by construction.

Status: KEPT, merged to main (branch iter14-sel-exact). best-aidator tag iter15-sel.

## Splice resume: the three traps between a design and a working cache-miss TTFT (iteration 17)
The census (2026-12-05, real server log): ~half the follow-up turns reuse everything (reused = generation
end), the rest re-prefill the WHOLE answer (reused = prompt end). Causes: mode A — a plain OpenAI client
drops `reasoning_content` on re-send, so the re-rendered prompt lacks the reasoning tokens; mode B — the
template trims, so a re-sent answer re-tokenises a token shorter. The splice resume keeps the engine's
canonical tokens (restore the generation-end snapshot, prefill only the tokens after the echoed answer)
whenever decode(old answer region) == decode(new answer region) after trim. Three traps, all found by the
aidator log (serve must set the default logger first — the engine logs through it, and `--log-level debug`
showed nothing):
1. Region alignment: the old region runs to seq_'s END and carries the committed "<|im_end|>" (the generated
   stop token); the new region stops at answer_end_token, BEFORE the message's "<|im_end|>". Compare with the
   old side's trailing "<|im_end|>" stripped, or the trimmed-text check fails on that one token.
2. Move-before-read: `seq_ = std::move(spliced)` leaves `spliced` empty; everything derived from it (the
   prefill offset, the client-facing reuse count, progress positions) must be computed BEFORE the move, and
   the reuse count is in PROMPT space (splice_boundary), not old-sequence space (the generation end) — the
   OpenAI layer rejects reused > prompt_tokens otherwise.
3. Snapshot semantics: a snapshot at position p holds the state of tokens [0..p) (position_ = tokens
   consumed; the next token is written at p), so a snapshot at p == lcp is reusable — `limit = lcp - 1`
   excluded exactly the generation-end snapshot on a full echo, the most common well-formed turn.
The spliced turn's context is the canonical conversation (the dropped reasoning stays in the KV), so it can
phrase an answer differently from a literal-echo cold reference — same facts, different words. That is the
design, not a bug: the engine's own tokens stay canonical across turns.

## Lever #7 was stale, and a gate can silently re-point a test (iteration 18)
The roadmap's last lever — "suffix lookup is OFF in DFlash mode (engine.cpp ~657)" — came from the
competitor survey, which read `use_lookup = Auto || Lookup` as "off when the DFlash2 runtime is active".
It is not: the bench AND Fast Friend's serve both run `--spec auto`, and under Auto the lookup source was
already live and winning rounds (aidator probe, PICKLE_SPEC_STATS=2: 3 of 64 rounds on a quote task, 1 of
16 on a repeat task, mostly narrow widths; PromptLookup's own hit/miss estimates + the long-match prior
are the calibration). What was actually missing: explicit `--spec dflash` excluded lookup in both places
(engine.cpp lookup_enabled, speculation.cpp use_lookup). Fix: both now include DFlash under
PICKLE_DFLASH_LOOKUP (default on; =0 disables). Under Auto the change is a no-op by construction — the
bench confirms it (real 825.3, best ever, everything else within noise).

Lesson: when a roadmap item cites a line number, check WHICH config runs that code path — the survey and
the roadmap both described a `--spec dflash` world nobody runs.

## The failing test measured the wrong path (iteration 18)
tests/test_nvfp4_moe failed (prefill rel RMSE 0.179 vs 6e-2) since 17a796f ("fast prefill only for long
chunks"): the test's <=35-token chunks fall below PICKLE_FAST_PREFILL_MIN=2048, so moe_prefill ran the
BF16 (exact-activation) path, while the oracle still picked its reference from `pre_ws.fp4` — a workspace
CAPABILITY flag, not what ran. 0.179 was exactly the bf16-vs-fp4 reference gap (dec_vs_pre proved it).
The FP4 path itself still agrees with the oracle (1.1-4.5%, the documented white-noise band) — forcing
PICKLE_FAST_PREFILL_MIN=0 passed. Fix is test-side: `fp4_path = pre_ws.fp4 && fast_prefill(T)` drives the
reference, tolerance and label, and a new T=2048 case covers the gate boundary + the TM=128 tile path
(moe_tile_rows), which no unit test had covered. All 5 tests now pass on aidator.

Lesson: a kernel that grows an env gate must check what its tests assert — the gate changed which path
runs without changing any signature, so the break was silent (bench never ran ctest).

## Iteration 19: moe_down is at the per-SM bandwidth cap, not a tiling problem (2026-12-06)
The "moe_down TILE 16->8" lever (COMPETITOR-WINS, from iter18) died on contact with the code and the numbers:
1. TILE 16->8 is structurally impossible: m16n8k16's M dimension is 16 weight rows (lane g and g+8) and
   load_w's row+8 partner offset is hardcoded; an 8-row block would read every row twice.
2. nuniq MEASURED (PICKLE_MOE_NUNIQ): T=8 -> 64 slots route to 12-35 unique experts, MEAN ~22 (the
   back-inferred 13-19 was too low; the "45% of bus" figure was circular — it assumed U without measuring).
   Traffic = U x 576 KiB x 40 layers ~ 500 MB/step at 490-630 us = 0.8-1.0 TB/s = 128 CTAs x ~8 GB/s/SM.
3. The per-SM cap is ~8-9 GB/s: moe_up (4096 CTAs, ~6 resident/SM) also lands at ~8.8 GB/s per SM. So
   moe_down's ~1.0 TB/s = (128 of 170 SMs) x the cap — the missing SMs, not the tiling, are the gap.
4. Every structural probe loses or washes (aidator, interleaved, iters=3): PAR=8 (32 warps) 492->518
   (spills); G-split G=2 (256 CTAs x 256 thr, 3 CTAs/SM, last-arrival combine, bit-exact) 494->506;
   G-split G=4 (512 CTAs) 494->608 — per-CTA bandwidth scales with thread count (~4 GB/s at 256 thr), so
   splitting trades CTA count for per-CTA BW and loses; PF2 (depth-2 prefetch, 106 regs, 0 spills, 1 CTA/SM)
   532->536 WASH — in-flight bytes are not the limit either.
Kept (neutral, all env-gated off): the nuniq dump, PICKLE_DOWN_PAR/SPLIT/PF2 gates, and a bit-exact
split-parity test (g=2,4 vs the unsplit kernel at T=1/4/8). What COULD still move moe_down: fewer bytes
per expert (the format is already NVFP4; the 64 KiB/expert of E4M3 scales is 11% of traffic) or overlapping
it with something else — not depth, not CTA count. The svg "miss" (1265-1268 vs 1278) is inside the run
noise floor; accept it or attack acceptance (draft quality), not the T=8 kernel.
