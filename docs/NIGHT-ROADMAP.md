# Night roadmap 2026-12-06/07 — build + test the levers, boost real-use performance

Plan from Fable 5.2 (fable_plan), grounded in the three research passes
(`docs/RESEARCH.md`, `docs/COMPETITOR-WINS.md`, `PROGRESS.md`). The loop executes it
one lever per iteration; this doc is the order and the keep/drop rules.

## Goal
Boost **real-use decode** — Fast Friend's actual settings (sampling + thinking, ~540-585 tok/s
seen live in `~/.cache/basalt-serve.log`), NOT the greedy bench. The greedy bench is a
**guardrail**: keep a change only if real-settings decode improves by more than the measured
noise floor AND no greedy metric drops >3% below `results/best-aidator.json`, quality holds
(QA >= 19/20, code >= 4/5), and greedy output is unchanged for the exact levers.

## The two machines (test on BOTH)
- **aidator1 — the A/B lab.** The Ralph loop benches every candidate here (`bench/pickle-bench <tag>`,
  `bench/on-aidator '<cmd>'`, bash timeout 2400 s), one GPU job at a time, never on the desktop.
  Compares `results/best-aidator.json`. This is where wins are *found* and trusted.
- **the desktop — real-use validator.** `bench/desktop-night.sh` (tmux `desktop-night`, watchdog
  `desktop-night-watch.sh`) benches the real overclocked engine every ~40 min when the local model is
  idle, by stopping/restarting the port-8090 server. Logs `results/desktop-night.log`, keeps
  `results/best.json` current. Noisier (quickshell steals up to 15%, P0/P1 swings): a desktop change
  counts only if >5% AND the same sign as on aidator. This is where wins are *confirmed on real hardware*.

## Baseline the 3% guardrail compares against
`results/best-aidator.json`, tag **upstream-sync** (after the exact-greedy fix re-baselined it):
svg 1206, codegen 1022, longcode 1056, chat 655, prose 592, prefill 20085, QA 20, code 5.
(Not the old 1273/1053 — the exact-greedy fix moved them; chat/prose went UP, svg/codegen DOWN.)

## Night order (one lever per iteration; deepseek free, at most ONE claude/fable per iteration)
1. **Real-settings bench (quick win, PREREQUISITE).** Add `real_chat`/`real_code`/`real_mixed`
   workloads (sampling + thinking, 4 seeds each, streaming, max_tokens 1500) to `bench/bench.py` +
   `bench/pickle-bench`; report `real` = geomean. Run `real-base` twice to get the **noise floor**.
   This is the keep criterion for everything after. Branch `real-bench`, merge to main.
2. **lm_head screened NVFP4 proxy head (deep, biggest broad gain).** Branch `iter11-lm-screen`
   (already started). ~287 MB proxy vs 485 MiB FP8 -> ~160-180 us floor vs 303 us; helps EVERY decode
   incl chat/prose. Gated by `PICKLE_LM_SCREEN`. **Parity test first** (argmax + top-20 agreement,
   T=1..8, 0 missed members) before benching — the iter6/8 failure mode was ranking drift cutting
   acceptance. Expected +5..15% on decode-heavy rows.
3. **gr_down FuseRows 8->4 retest (quick).** iter10 was bench-neutral on aidator; retest under real
   settings. Likely neutral -> drop for good. ~30 min.
   **DONE (iter13): wash on real (764.1 vs 763.0, noise); fr4 wins svg/codegen, fr8 wins chat/prose;
   keep 4, lever done. PICKLE_GR_FUSEROWS gate stays.**
4. **Per-round draft confidence -> verify width (medium, the real SVG/codegen lever).** Branch
   `iter12-round-conf`. Pick T per round from the drafter's own per-position confidences to maximise
   accepted/cost. Greedy output must stay bit-identical. Gated by `PICKLE_ROUND_CONF`.
   **DONE + KEPT (iter13): the night's biggest win — real 764 -> 824.5 (+8%), svg 1266/1278,
   codegen 1033/1034 MET, greedy bit-identical, default on (PICKLE_ROUND_CONF=0 disables).**
5. **Exact faster block scorer at depth (deep, second track, bit-exact).** Branch `iter13-sel-exact`.
   The real long-context limit: scoring costs 2.6->4.5 us per 1K tokens (~8 ms/step at 1M). Fix the
   fallback above 65536 blocks. Verify QW_SEL_DUMP byte-identical at pos 60K/250K/500K. Matters because
   live conversations already run ~125-133K-token prompts.
   **DONE + KEPT (iter14+15, branch iter14-sel-exact): select -58% @250K, -10% @60K, T=8 verify step -20%
   @500K; prefill records bit-identical, verify within non-determinism; longcode regression (-6%) fixed to
   -0.7%; real flat (824.1 vs 824.5); merged, best-aidator tag iter15-sel.**
6. **Cache-miss TTFT / resume (medium, CPU-only, exact).** Branch `iter14-resume`. Fix the re-tokenise
   mismatch so a turn resumes at the generation end instead of re-prefilling the whole answer.
   **DONE + KEPT (iter16+17, branch iter16-resume): splice resume works — mode A (client drops reasoning)
   cached 3910/3930 + full echo 4260/4279, prefill 0.019 s, ttft 0.061 s vs 0.211 s cold; three traps fixed
   (im_end strip on the old side, move-before-read of `spliced`, snapshot at p == lcp reusable); resume_test.py
   A/B passes cache-off/on x gate-off/on; bench neutral (real 824.1 = best, QA 20/20, code 5/5).**
7. **Suffix-lookup in DFlash mode (cheap, only if the night has time).** Branch `iter15-lookup`,
   `PICKLE_DFLASH_LOOKUP`. Lookup is OFF in DFlash mode (engine.cpp ~657); allow it on long matches.
   **DONE (iter18): the premise was stale — bench + serve run `--spec auto`, where lookup was already
   live and wins rounds (probe: 3/64 quote rounds, 1/16 repeat rounds). The change completes explicit
   `--spec dflash` (use_lookup excluded it there); PICKLE_DFLASH_LOOKUP=0 disables. Bench-neutral (no-op
   under Auto, as constructed). Also fixed: tests/test_nvfp4_moe measured the wrong path since the
   fast-prefill gate (17a796f) — it now derives the reference from the effective path and covers T=2048.**

## Deferred to a later night
- RAM tier for old KV past 256K (only after lever 5 is kept) and the real-text quality check >256K.
  **NOW UNLOCKED (lever 5 kept): this is iteration 20's track** (tools/ramkv/, design in RESEARCH.md).

## Post-night (2026-12-06, iter19): levers 1-7 + moe_down tiling are SPENT
moe_down TILE 16->8 is structurally impossible (m16 M-dim) and every replacement probe (PAR=8, G-split
2/4, depth-2 prefetch) loses or washes: the stage sits at the per-SM BW cap (~8-9 GB/s) x 128 of 170 SMs
(nuniq ~22 measured). svg 1265-1268 vs 1278 is inside the run noise floor. Remaining directions: the RAM
tier (second track b), acceptance/draft quality, or accepting the noise.
- Selector-lattice top-k drafting (deep; PROGRESS.md records draft acceptance is not a lever tonight).

## End-of-night verification (did performance actually get boosted?)
- **aidator (trusted):** `real` (geomean of real_chat/real_code/real_mixed) higher than the start-of-night
  `real-base` mean by more than the noise floor (realistic total if levers 1+2 land: +8..15%), every greedy
  metric within 3% of the upstream-sync baseline, QA >= 19/20, code >= 4/5, greedy output unchanged for the
  exact levers. Each kept lever merged to main + pushed with a PROGRESS.md entry; dropped levers leave main
  untouched.
- **desktop (validator):** `results/desktop-night.log` shows the same direction on the real_* rows
  (median of last runs vs first runs), counted only if >5% and same sign as aidator.
- If `real` did not move beyond noise on aidator, the night did NOT boost performance, whatever the
  greedy rows say.

## Post-noon queue: wezgine cross-ref (2026-12-06 ~11:00)

Wezter forked our `8279d33` and proved five levers on the same hardware class
(full analysis + cherry-pick plan in `docs/CROSS-REF-WEZGINE.md`; his repo is
git remote `wezgine`). After iteration 21 lands, take these IN THIS ORDER,
one lever per iteration, same keep rules:

1. **FP8 A8 prefill + kSnapshotInterval 16384** — cherry-pick `a491b88`,
   `145a93b`, `4a43aaa` from `wezgine/main`. Expect prefill up big (+30 % on
   his box), decode untouched.
2. **INT8-TC screened 2-bit lm_head** — cherry-pick `7b6e1b7`, `8b5be6a`,
   `cf55d55`. Reverses our iter11 drop with a quality-preserving
   implementation (-200 µs/step, Think +15.4 % sampled). Parity: QA 20/20,
   code 5/5.
3. **gdn_gating fuse + inline gdn.ab** — cherry-pick `1b82677`, `ed7b98c`.
   Bit-exact launch-count win.
4. **Parallel DFlash2 selector + splice thresholds** (`2333144`, `1f141da`)
   ON TOP of iter13's conf controller — stack, don't replace.
5. **MinBlocksPerSm=8 shapes** (`43acb32`, `0bc39be`) retest vs iter9.

Conflicts expected in `src/model/forward.cpp` (both sides edited it).

### Post-noon queue status (2026-12-06 ~12:30)

Lever 1 (A8 prefill + snapshot 16384): **ADOPTED** — prefill +30.3% (26035).
Lever 2 (INT8-TC screened lm_head): **ADOPTED** — greedy + sampled, QA kept.
Lever 3 (gdn fuse): **ADOPTED**; its inline half **REJECTED** via
`PICKLE_GDN_INLINE=0` default (lost on both machines, see PROGRESS.md).
Lever 6 (hi+lo drop): adopted (prefill-only, rides with A8).
Lever 4 (parallel selector + splice): still open — batch 2, test on top of
iter13's conf controller. Lever 5 (MinBlocks shapes): still open — retest.
