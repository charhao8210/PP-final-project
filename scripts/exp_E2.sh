#!/usr/bin/env bash
# E2：load balancing（RQ1）—— T1（不記憶化），N = 1e8，執行緒依序綁「4 大核 → 4 小核」
#   chunk：8 執行緒下 block／cyclic／dynamic × chunk = 1、16、256、4096、65536（另存每個執行緒的明細）
#   scale_block／scale_cyclic／scale_dynamic：執行緒 1–8 的 strong scaling（cyclic、dynamic 用 chunk 4096）
#   biglittle：只用 4 大核或只用 4 小核（在 big／little partition 上跑），比較 block 與 dynamic
# 用法：sbatch -p mixed -N1 -n1 -c8 -t 10 scripts/exp_E2.sh chunk
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
N=1e8
P="bin/collatz_pthread -N $N --variant none"
export CZ_PIN=$BIGFIRST
case ${1:-} in
chunk)
    bench E2 T8_block $P -T 8 -s block
    detail E2 $P -T 8 -s block
    for s in cyclic dynamic; do
        for c in 1 16 256 4096 65536; do
            bench E2 T8_${s}_c$c $P -T 8 -s $s -c $c
            detail E2 $P -T 8 -s $s -c $c
        done
    done ;;
scale_block|scale_cyclic|scale_dynamic)
    s=${1#scale_}
    for T in 1 2 3 4 5 6 7 8; do bench E2 scale_${s}_T$T $P -T $T -s $s -c 4096; done ;;
biglittle)   # 在 big 或 little partition 上執行；CPU 由 Slurm 決定，不另外綁核
    unset CZ_PIN
    part=${SLURM_JOB_PARTITION:-unknown}
    for s in block dynamic; do bench E2 ${part}4_$s $P -T 4 -s $s -c 4096; detail E2 $P -T 4 -s $s -c 4096; done ;;
*) echo "usage: $0 chunk|scale_block|scale_cyclic|scale_dynamic|biglittle"; exit 1 ;;
esac
