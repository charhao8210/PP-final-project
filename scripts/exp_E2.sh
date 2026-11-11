#!/usr/bin/env bash
# E2：load balancing（RQ1）—— T1（不記憶化），N = 1e8，執行緒依序綁「4 大核 → 4 小核」
#   chunk：8 執行緒下 block／cyclic／dynamic × chunk = 1、16、256、4096、65536（另存每個執行緒的明細）
#   scale_block／scale_cyclic／scale_dynamic：執行緒 1–8 的 strong scaling（cyclic、dynamic 用 chunk 4096）
#   perf：chunk 1 vs 4096 的 perf stat
#   biglittle：4 執行緒只綁 4 大核或只綁 4 小核，比較 block 與 dynamic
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
perf)        # chunk 太小時慢在哪裡：比較 chunk 1 與 4096 的指令數、cycles、cache miss
    for s in cyclic dynamic; do
        for c in 1 4096; do perfstat E2 T8_${s}_c$c $P -T 8 -s $s -c $c; done
    done
    perfstat E2 T8_block $P -T 8 -s block ;;
biglittle)   # 4 執行緒只綁大核 vs 只綁小核（sbatch 的批次腳本看得到整台 8 核，partition 不會限制，所以要自己綁）
    for set in big:0,2,4,6 little:1,3,5,7; do
        export CZ_PIN=${set#*:}
        for s in block dynamic; do bench E2 ${set%%:*}4_$s $P -T 4 -s $s -c 4096; detail E2 $P -T 4 -s $s -c 4096; done
    done ;;
*) echo "usage: $0 chunk|scale_block|scale_cyclic|scale_dynamic|perf|biglittle"; exit 1 ;;
esac
