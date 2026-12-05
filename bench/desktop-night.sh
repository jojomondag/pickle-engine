#!/bin/bash
# Track B of the night: real-use benchmarks on THIS computer's 5090 (the engine that serves the user;
# LACT-overclocked, shares the card with quickshell). Track A (the Ralph loop) A/B-benches candidates on
# aidator. This track confirms the wins on real hardware and keeps results/best.json current.
# Each cycle stops + restarts the model server (8090): one big model fits the card. Spaced, not continuous.
# Stop with: touch ~/Work/pickle-engine/.ralph/stop
cd "$HOME/Work/pickle-engine" || exit 1
LOG=results/desktop-night.log
sleep 180   # let the orchestrating turn finish and report first
while [[ ! -f .ralph/stop ]]; do
  tag="desktop-$(date +%m%d-%H%M)"
  {
    echo "==== $(date '+%F %T') desktop real-use bench $tag ===="
    PICKLE_HOST= bench/pickle-bench "$tag"
    echo "==== done $(date '+%F %T') $tag ===="
  } >> "$LOG" 2>&1
  sleep 2400
done
echo "$(date '+%F %T') desktop-night loop ended (stop file)" >> "$LOG"