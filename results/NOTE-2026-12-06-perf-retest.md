# Performance re-test — 2026-12-06 ~17:00, desktop (this computer), same GPU, same hour

Two binaries benched back-to-back on THIS 5090 (`bench/bench.py`, identical harness):

| run | binary | commit |
|---|---|---|
| ab-main | loop HEAD `build/apps/qwengine-serve` | 35ffd4f (main) |
| ab-wz | wezgine-boost worktree `/tmp/wt-wz/build/apps/qwengine-serve` | f1e8c1a |

## Numbers (this computer)

| metric | ab-main (35ffd4f) | ab-wz (f1e8c1a) | delta |
|---|---|---|---|
| QA | 20/20 | 20/20 | = |
| code | 5/5 | 5/5 | = |
| svg | **1275** | 1205 | −5.5% |
| codegen | **1047** | 1035 | −1.1% |
| longcode | 1051 | **1108** | +5.4% |
| chat | 650 | **667** | +2.6% |
| prose | 565 | **592** | +4.8% |
| prefill | 24485 | **25154** | +2.7% |
| **real** | 350.6 | **802.8** | **+129%** |
| real_chat | 345.3 | **674.1** | +95% |
| real_code | 343.3 | **769.9** | +124% |
| real_mixed | 363.5 | **996.8** | +174% |

Spec acceptance under sampling (real_chat, req 41): ab-main **210/1421 = 14.8%**, ab-wz **851/1848 = 46.1%**.

## Why: the 16-cand selector is the regression on the desktop

`git log 4faba72..35ffd4f` shows exactly two spec commits landed on main after the fast baseline:
- `b218c2a` parallel 16-cand DFlash2 selector + calibrated per-draft confidence
- `4798053` greedy suffix-lookup tail splice into DFlash2

Under **greedy** they win (svg 1275, the highest seen today). Under **sampling + thinking** (Fast
Friend's real mode) the parallel selector's acceptance collapses to ~15% on the desktop, so real decode
halves (350 vs 800). The wezgine-boost build keeps the OLD selector under sampling: 46% acceptance,
real 802.8.

This is the same shape as the aidator finding in PROGRESS.md: the 16-cand selector helped greedy but
the desktop real decode is what the user feels, and there it loses.

## Cross-check against today's earlier desktop runs

| run | time | real | note |
|---|---|---|---|
| desktop-1206-1359 | 13:59 | 804.6 | fast main (pre-16-cand) |
| desktop-1206-1611 | 16:11 | 778.9 | fast main |
| desktop-1206-1652 | 16:52 | 361.8 | slow (16-cand main) |
| ab-now | 16:56 | 348.7 | slow (16-cand main) |
| ab-main | 16:59 | 350.6 | slow (16-cand main) — reproducible |
| ab-wz | 17:00 | 802.8 | wezgine-boost — fast, reproducible |

The slow ~350 is reproducible across three runs of the 16-cand main binary; the fast ~800 is
reproducible across the two fast-main runs and the wezgine build. Not noise.

## Verdict

On THIS computer, the keep rule (real flat-or-better, no greedy >3% worse) is **not** met by main
35ffd4f: real 350.6 vs the fast baseline 804.6 (−56%), and svg is the only greedy metric that improved.
The wezgine-boost build (f1e8c1a) is the fast one on the desktop: real 802.8, prefill 25154, longcode
+5.4%, prose +4.8%, chat +2.6%, with svg −5.5% (1205 vs 1275) the one greedy cost.

Note the standing issue from 16:40: main e0a44e3 wrote garbage on every reply and the release was rolled
back to 4faba72. 35ffd4f (one commit later) answers correctly (QA 20/20, code 5/5) but is the slow-real
16-cand build. The running engine on :8090 is 4faba72 (fast, correct). wezgine-boost is fast AND correct.
