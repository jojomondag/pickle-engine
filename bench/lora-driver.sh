#!/bin/bash
# sup-lmhead-lora measurement driver (aidator, ~/Work/pickle-engine-lora). Every GPU job takes the GPU
# lock itself, one job per lock, each under timeout 1200. Tools that lock themselves are not wrapped.
#   nohup bench/lora-driver.sh [stage...] > results/lora-driver.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PATH=/opt/cuda/bin:$PATH
L=/home/josef/Work/basalt-test/ckpt/loras/multilingual-fix
S=build/apps/qwengine-serve
LK="flock $HOME/.pickle-gpu.lock timeout 1200"
mkdir -p results/lora
stages=${*:-leak probe gw bench abreal abagent}
for st in $stages; do
  echo "=== $st $(date +%T)"
  case $st in
    leak)
      for side in off on; do
        e=(); [[ $side == on ]] && e=(--env PICKLE_LMHEAD_LORA=$L)
        $LK python3 bench/leak_test.py $S results/lora/leak-$side-eu.json --langs sv,de "${e[@]}"
        $LK python3 bench/leak_test.py $S results/lora/leak-$side-as.json --langs ja,ko,th "${e[@]}"
      done ;;
    probe)
      for side in off on; do
        e=(--env PICKLE_GREEDY_PROBE=1); [[ $side == on ]] && e+=(--env PICKLE_LMHEAD_LORA=$L)
        $LK python3 bench/leak_test.py $S results/lora/probe-$side.json --langs sv,th,ja --seeds 1 --greedy \
          --max-tokens 300 "${e[@]}"
      done ;;
    gw)
      $LK python3 bench/greedy-width.py --no-lock --serve $S --tag lora --probe \
        --config off: --config on:PICKLE_LMHEAD_LORA=$L ;;
    bench)
      for i in 1 2 3 4 5; do
        PICKLE_HOST= PICKLE_SKIP_CTEST=1 timeout 1200 bench/pickle-bench lora-off$i | tail -n 14
        PICKLE_LMHEAD_LORA=$L PICKLE_HOST= PICKLE_SKIP_CTEST=1 timeout 1200 bench/pickle-bench lora-on$i | tail -n 14
      done ;;
    abreal)
      timeout 1200 python3 bench/ab-real.py --a $S --b $S --env-b PICKLE_LMHEAD_LORA=$L --seeds 8 --rounds 4 \
        --tag lora-real 2>&1 | tail -n 25 ;;
    abagent)
      timeout 1200 python3 bench/ab-real.py --workload agent2 --a $S --b $S --env-b PICKLE_LMHEAD_LORA=$L \
        --seeds 4 --rounds 2 --tag lora-agent2 2>&1 | tail -n 25 ;;
  esac
done
echo "=== done $(date +%T)"
