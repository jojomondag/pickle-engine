# PROGRESS

Iteration log of the PickleEngine Ralph loop. Baseline = qwengine as forked (2026-12-05).

## Baseline (qwengine fork, unchanged)
svg 1275, codegen 1047, chat 478, prose 371, prefill 13132, QA 20/20, code 5/5. Weakest vs target: prefill (-25%), prose (-10%), chat (-5%).

## Iteration 1 (aborted)
Started prefill profiling (uncommitted on branch iter1-prefill: src/model/prefill_prof.h, scripts/prefill-prof.sh, changes in forward.cpp/runtime.cpp), but ran a profiling server on the local GPU and stopped the loop's own model server, so the session died. Next: continue the prefill profiling ON AIDATOR (ssh aidator1), never locally.

## Iteration 2 (aborted)
The model spent its whole 32k output budget thinking in one reply and never acted. The server now caps thinking at 8192 tokens per reply. Next: act in small steps; continue prefill profiling on aidator.

## Iteration 3 (crashed)
ask_advisor crashed pi (its a2a-advisor helper was missing after the reinstall). Fixed: the advisor now asks Claude directly and can no longer crash the session. Iteration 3 had been reading the GatedDeltaNet recurrent/prefill kernels (src/kernels/gdn) for the prefill gap.
