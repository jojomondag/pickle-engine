#!/bin/bash
# i32-w2 driver on aidator: guardrail benches, ab-real, logit dumps. Each GPU job takes/releases the lock itself.
cd ~/Work/pickle-engine-i32-w2
export PATH=/opt/cuda/bin:$HOME/.local/bin:$PATH
L=results/i32-w2-drive.log
log(){ echo "$(date +%T) $*" >> $L; }
S=$PWD/build/apps/qwengine-serve
P=$PWD/build/apps/qwengine-profile
CK=$HOME/Work/basalt-test/ckpt
stage=${1:-all}
if [[ $stage == all || $stage == bench ]]; then
# rounds 1, 2 one lock hold each, then 3-5 in one ~10 min hold (the queue was losing every gap)
for grp in ${GROUPS_:-1 2 3,4,5}; do
  log "rounds $grp waiting for lock"
  flock $HOME/.pickle-gpu.lock env PICKLE_LOCK_HELD=1 bash -c '
    for i in '"${grp//,/ }"'; do for side in off A B AB; do
      [[ -f results/bench-i32-w2-${side}$i.json ]] && continue
      envs=""
      [[ $side == A ]] && envs="PICKLE_QSA_FIXED_SPLITS=1"
      [[ $side == B ]] && envs="PICKLE_SMALL_PREFILL=1"
      [[ $side == AB ]] && envs="PICKLE_QSA_FIXED_SPLITS=1 PICKLE_SMALL_PREFILL=1"
      echo "$(date +%T) bench ${side}$i start ($envs)" >> '$L'
      env $envs PICKLE_HOST= PICKLE_SKIP_CTEST=1 timeout 900 bench/pickle-bench i32-w2-${side}$i > results/i32-w2-${side}$i.out 2>&1
      echo "$(date +%T) bench ${side}$i rc=$?" >> '$L'
    done; done'
done
fi
if [[ $stage == all || $stage == ab ]]; then
for side in ${ABSIDES:-B A}; do
  envs=()
  [[ $side == A || $side == AB ]] && envs+=(--env-b PICKLE_QSA_FIXED_SPLITS=1)
  [[ $side == B || $side == AB ]] && envs+=(--env-b PICKLE_SMALL_PREFILL=1)
  log "ab-real off-vs-$side start"
  python3 bench/ab-real.py --a $S --b $S "${envs[@]}" --seeds 8 --rounds 4 --tag i32-w2-real-$side --first-server-timeout 1100 > results/i32-w2-real-$side.out 2>&1
  log "ab-real $side rc=$?"
done
fi
if [[ $stage == all || $stage == logit ]]; then
dump(){ name=$1; sweep=$2; shift 2
  log "logit $name start"
  env "$@" timeout 600 $P --model-dir $CK/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe --dflash-dir $CK/Qwen4-35B-A3B-Dflash2 \
    --ctx 131072 --prefill-chunk 4096 --pos 100000 --text results/i32-w2-text.txt --delta-sweep $sweep \
    --logit-dump /tmp/i32w2-$name.bin > results/i32-w2-logitdump-$name.txt 2>&1
  log "logit $name rc=$?"; }
SW=8,16,24,48,64,128,256,400
log "logit waiting for lock"; exec 8>$HOME/.pickle-gpu.lock; flock 8   # all six dumps (~6 min) in one hold
dump off $SW PICKLE_X=0
dump off2 $SW PICKLE_X=0
dump B $SW PICKLE_SMALL_PREFILL=1
dump A $SW PICKLE_QSA_FIXED_SPLITS=1
dump AB $SW PICKLE_QSA_FIXED_SPLITS=1 PICKLE_SMALL_PREFILL=1
dump rechunk 8,16,16,8,48,64,128,256,400 PICKLE_X=0
flock -u 8; exec 8>&-
for n in off2 B A AB rechunk; do python3 bench/logit_compare.py /tmp/i32w2-off.bin /tmp/i32w2-$n.bin --chunks $SW > results/i32-w2-logitcompare-off-$n.txt 2>&1; done
python3 bench/logit_compare.py /tmp/i32w2-rechunk.bin /tmp/i32w2-B.bin --chunks $SW > results/i32-w2-logitcompare-rechunk-B.txt 2>&1
rm -f /tmp/i32w2-*.bin /tmp/i32w2-*.bin.state
log "logit done"
fi
if [[ $stage == all || $stage == ab2 ]]; then
ABSIDES=AB
for side in AB; do
  log "ab-real off-vs-$side start"
  python3 bench/ab-real.py --a $S --b $S --env-b PICKLE_QSA_FIXED_SPLITS=1 --env-b PICKLE_SMALL_PREFILL=1 --seeds 8 --rounds 4 --tag i32-w2-real-$side --first-server-timeout 1100 > results/i32-w2-real-$side.out 2>&1
  log "ab-real $side rc=$?"
done
log "ab-real agent B start"
python3 bench/ab-real.py --a $S --b $S --env-b PICKLE_SMALL_PREFILL=1 --workload agent --agent-depth 100000 --seeds 4 --rounds 4 --tag i32-w2-agent-B --first-server-timeout 1100 > results/i32-w2-agent-B.out 2>&1
log "ab-real agent B rc=$?"
fi
log "DONE $stage"
