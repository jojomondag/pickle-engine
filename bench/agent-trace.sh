#!/bin/bash
# One GPU job: start a server with the round trace on, run the synthetic agent turns, stop the server.
#   bench/agent-trace.sh <tag> [agent_turns.py args...]      (env: extra engine switches are passed through)
# Writes results/agent-<tag>.json, results/agent-<tag>.trace.jsonl, results/agent-<tag>.server.log.
set -u
cd "$(dirname "$0")/.."
tag=$1; shift
B=$HOME/Work/basalt-test; PORT=${AGENT_PORT:-8096}
rm -f results/agent-$tag.trace.jsonl
PICKLE_ROUND_TRACE=$PWD/results/agent-$tag.trace.jsonl PICKLE_LOOP_GUARD=0 ./build/apps/qwengine-serve \
  --model-dir $B/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe --dflash-dir $B/ckpt/Qwen4-35B-A3B-Dflash2 \
  --ctx ${AGENT_CTX:-131072} --prefill-chunk 4096 --kv k8v8 --spec auto --host 127.0.0.1 --port $PORT \
  > results/agent-$tag.server.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for _ in $(seq 100); do curl -fs -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; sleep 3; done
python3 bench/agent_turns.py --port $PORT --out results/agent-$tag.json "$@"
