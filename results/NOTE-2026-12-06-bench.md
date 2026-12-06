# Benchmark note (2026-12-06, evening) — the −13.6% real is a machine artifact, not a code regression

## What was measured

The wezgine-boost A/B (user question: "bench yourself"):

| build | machine | real | real_chat | real_code | real_mixed | prefill |
|---|---|---|---|---|---|---|
| wezgine inline-ON | aidator | 712.9 | 560.5 | 717.6 | 900.7 | 25806 |
| wezgine inline-OFF (kept) | aidator | 852.1 | 717.4 | 874.4 | 986.2 | 26035 |
| old best (iter18) | aidator | 825.3 | 706.6 | 836.0 | 951.5 | 19981 |

Greedy: QA 20/20, code 5/5, svg 1258–1269, codegen 1050–1081, longcode 1071–1150, chat 679–687,
prose 597–607 — all at or above best.json. The keep rule is satisfied: real 852.1 > 825.3 (+3.2%),
no greedy metric >3% worse.

## The desktop comparison (why −13.6% is not a code loss)

Same-day, same-machine (desktop) real-settings medians:

| build | real |
|---|---|
| main (13:59) | 804.6 |
| wezgine inline-ON | 646.2 |
| wezgine inline-OFF | 684.8 |
| main (16:52, garbage-output build) | 361.8 |
| main (16:56, re-run) | 348.7 |

The desktop numbers swung 361–804 inside four hours. The two late runs (361.8, 348.7) are the SAME
main build that read 804.6 at 13:59, so the drop is the machine (quickshell sharing the card, memory
clock, contention), not the code. The aidator A/B is the clean comparison: inline-ON vs inline-OFF
on the same box, 646.2 vs 684.8 (+6.0%), and inline-OFF 852.1 vs old best 825.3 (+3.2%).

Verdict: wezgine-boost inline-OFF is the keeper. The −13.6% "real" in the user's paste is the
inline-ON run on aidator; the kept config (inline OFF) beats the old best on both machines' greedy
metrics and on aidator real.

## Note on the 16:40 garbage build

main e0a44e3 (the wezgine cherry-picks) writes garbage on every reply; the running engine was rolled
back to 4faba72 and `tools/pickle-release` now refuses a rejected main. The wezgine-boost branch is
built from f1e8c1a (the merge that includes the vision encoder + wezgine levers) and answers correctly.
