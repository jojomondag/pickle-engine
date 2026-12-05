#!/bin/bash
# Watchdog for the desktop-night track: run bench/desktop-night.sh; if it exits WITHOUT the stop file
# (a crash), restart it. desktop-night.sh loops internally until .ralph/stop, so this only fires on a
# crash. Started as its own tmux session (desktop-night).
cd "$HOME/Work/pickle-engine" || exit 1
while [[ ! -f .ralph/stop ]]; do
  ./bench/desktop-night.sh
  sleep 30
done
