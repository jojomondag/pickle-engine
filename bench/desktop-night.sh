#!/bin/bash
# Track B of the night: real-use benchmarks on THIS computer's 5090 (the engine that serves the user;
# LACT-overclocked, shares the card with quickshell). Track A (the Ralph loop) A/B-benches candidates on
# aidator. This track confirms the wins on real hardware and keeps results/best.json current.
# Each cycle stops + restarts the model server (8090): one big model fits the card. That server is also
# the brain of every local agent (Fast Friend, the Ralph loop, this assistant), so stopping it mid-turn
# kills their turn. So a cycle is skipped only while the local model was serving a request VERY recently
# (a real mid-turn), read from the server log's mtime — NOT while an agent process merely exists (always
# true, which made the 698f599 version skip forever and never bench). After MAXSKIP consecutive skips it
# benches anyway, so the desktop still gets data on a busy night.
# Stop with: touch ~/Work/pickle-engine/.ralph/stop
cd "$HOME/Work/pickle-engine" || exit 1
LOG=results/desktop-night.log
SRVLOG="$HOME/.cache/basalt-serve.log"
ACTIVE=120          # a request this recent (s) means an agent is mid-turn -> skip
MAXSKIP=12          # bench anyway after this many consecutive skips (~60 min of patience)
skips=0
while [[ ! -f .ralph/stop ]]; do
  age=99999
  if [[ -f "$SRVLOG" ]]; then
    m=$(stat -c %Y "$SRVLOG" 2>/dev/null || echo 0)
    age=$(( $(date +%s) - m ))
  fi
  FORCE=.ralph/force-desktop-bench
  if [[ -f "$FORCE" ]]; then
    rm -f "$FORCE"   # one-shot: force the next cycle to bench, then consume it
  elif (( age < ACTIVE && skips < MAXSKIP )); then
    skips=$((skips + 1))
    echo "$(date '+%F %T') skipped ($skips/$MAXSKIP): local model served a request ${age}s ago" >> "$LOG"
    sleep 300
    continue
  fi
  skips=0
  tag="desktop-$(date +%m%d-%H%M)"
  {
    echo "==== $(date '+%F %T') desktop real-use bench $tag ===="
    PICKLE_HOST= bench/pickle-bench "$tag"
    echo "==== done $(date '+%F %T') $tag ===="
  } >> "$LOG" 2>&1
  sleep 2400
done
echo "$(date '+%F %T') desktop-night loop ended (stop file)" >> "$LOG"
