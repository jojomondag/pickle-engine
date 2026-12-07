Iteration 32 W5: DFlash selector-head adaptation re-scored on the user's REAL turns (aggregates only; the dumps,
labels and trained weights stay in ~/scratch/i32-w5 on the desktop, private).
Data (MEASURED): bench/real_round_trace.py extract --sessions 27 --per-session 16 --min 40000 --max 177000 ->
17 recorded sessions x 16 consecutive turns = 272 turns, replayed twice (think = no thinking field, nothink),
desktop, --spec auto, PICKLE_DADAPT_DUMP + PICKLE_ROUND_TRACE in the same run, joined by tools/dadapt/real_label.py
(0 token mismatches). 53,185 auto-policy rounds, 171,742 tokens, 369,753 teacher-forced slots, 53,185 blocks.
Splits (a session's two variants always on one side; validation = 2 whole training sessions):
  A by time: train the 10 earliest sessions (2026-12-05 23:38 .. 12-06 04:00), test the 7 latest (08:24 .. 21:48,
    incl. all 5 current-era non-thinking sessions): 224 test turns, 8,430 rounds.
  B by session, interleaved in time: every third session held out: 192 test turns, 11,440 rounds.
Run: tools/dadapt/real_runs.sh <name> [train.py args] with SPLIT=A|B (CPU torch).
Files: <split>_<run>.txt/json; chatcode.txt = real-trained heads on iteration 31's chat/code dumps (aidator).
