Aggregates only (no text, no token ids) from tools/round_class.py on PICKLE_ROUND_TRACE files.
real-*: the user's recorded Fast Friend turns replayed on the desktop (bench/real_round_trace.py; the prompts
and traces stay in ~/scratch/sup-real-round-trace): r1 = 3 sessions x 16 consecutive turns (61-120K tokens),
r2 = 3 current-era sessions x 16 turns spread over 92-177K tokens. synth-*: bench.py PICKLE_REAL_AGENT=1
(115K / 172K, 17 requests each). think = no thinking field (as pi sends), nothink = thinking off.
