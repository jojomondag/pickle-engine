#!/bin/bash
cd ~/Work/pickle-engine-i32-w2
echo "$(date +%T) ab-real A dropped (queue too long), AB instead" >> results/i32-w2-drive.log
python3 bench/ab-real.py --a $PWD/build/apps/qwengine-serve --b $PWD/build/apps/qwengine-serve --env-b PICKLE_QSA_FIXED_SPLITS=1 --env-b PICKLE_SMALL_PREFILL=1 --seeds 8 --rounds 4 --tag i32-w2-real-AB --first-server-timeout 1100 > results/i32-w2-real-AB.out 2>&1
echo "$(date +%T) ab-real AB rc=$?" >> results/i32-w2-drive.log
