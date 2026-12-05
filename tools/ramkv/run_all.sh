#!/bin/bash
export PATH=/opt/cuda/bin:$PATH
cd ~/Work/pickle-engine-ramkv
M=~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe
D=~/Work/basalt-test/ckpt/Qwen4-35B-A3B-Dflash2
mkdir -p out
for w in a b; do
  QW_SEL_DUMP=out/sel_$w.bin ./build/apps/qwengine --model-dir $M --dflash-dir $D --ctx 262144 --prefill-chunk 4096 --kv k8v8 --spec auto --no-cuda-graph --messages wl/$w.json --max-new 1500 --thinking-budget 600 --stats > out/gen_$w.txt 2> out/gen_$w.err
  echo "gen $w exit $?" >> out/status
done
for pos in 60000 250000; do
  ./build/apps/qwengine-profile --model-dir $M --dflash-dir $D --ctx 262144 --prefill-chunk 4096 --pos $pos --iters 3 > out/prof_k8v8_$pos.txt 2>&1; echo "prof $pos exit $?" >> out/status
done
for pos in 250000 500000; do
  ./build/apps/qwengine-profile --model-dir $M --dflash-dir $D --ctx 524288 --prefill-chunk 4096 --kv4 --pos $pos --iters 3 > out/prof_k8v4_$pos.txt 2>&1; echo "prof4 $pos exit $?" >> out/status
done
echo ALLDONE >> out/status
