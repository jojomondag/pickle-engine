#!/bin/bash
# Iteration 32 W5: draft-head adaptation re-scored on the user's REAL turns (CPU only, private data in $D).
# usage: tools/dadapt/real_runs.sh <run-name> [extra train.py args]
# Data: $D/e-{think,nothink}.lab.npz from bench/real_round_trace.py + parse.py + real_label.py (17 sessions x 16
# turns, both variants; a session's two variants are always on the same side of a split).
# SPLIT=A (by time: train on the 10 earliest sessions, test on the 7 latest, incl. the 5 current-era ones)
# SPLIT=B (by session, interleaved in time: every third session held out)
set -e
D=${D:-$HOME/scratch/i32-w5/rt2}; P=${P:-$HOME/scratch/i32-w5/venv/bin/python}; OUT=${OUT:-$HOME/scratch/i32-w5/runs}
name=$1; shift
case ${SPLIT:-A} in
  A) TRS=16,7,12,10,4,15,9,8,14,11; VAL=14,11; TES=2,13,6,3,5,0,1 ;;
  B) TRS=16,12,10,15,9,14,11,13,6,5,0; VAL=14,5; TES=7,4,8,2,3,1 ;;
esac
mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
DADAPT_CPU=1 nice $P tools/dadapt/train.py \
  --train $D/e-think.lab.npz:s=$TRS $D/e-nothink.lab.npz:s=$TRS --val-sess $VAL \
  --test ${TEST_OVERRIDE:-$D/e-think.lab.npz:s=$TES $D/e-nothink.lab.npz:s=$TES} \
  --classes --qrounds --boot 1000 --json-out "$OUT/$name.json" "$@" 2>&1 | grep -v "^step [0-9]*[1-9]0 \|UserWarning\|Consider using\|round(float" | tee "$OUT/$name.txt"
