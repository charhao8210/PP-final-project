#!/usr/bin/env bash
# E4：分配方式 × 共享記憶化的交互作用（RQ3）—— T3 shared，8 執行緒，N = 5e8，M = 1e8
#   block；cyclic、dynamic × chunk = 1、256、4096、65536、1048576
# 用法：sbatch -p mixed -N1 -n1 -c8 -t 10 scripts/exp_E4.sh
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
P="bin/collatz_pthread -N 5e8 -M 1e8 --variant shared -T 8"
export CZ_PIN=$BIGFIRST
bench E4 block $P -s block
for s in cyclic dynamic; do
    for c in 1 256 4096 65536 1048576; do bench E4 ${s}_c$c $P -s $s -c $c; done
done
