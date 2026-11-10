#!/usr/bin/env bash
# E7：GPU 記憶化與演算法優化（RQ5、RQ6）—— N = 1e9，block 256。在 GPU 機器上由 scripts/gpu_run.sh 呼叫。
#   C1／C2（batch 16）× M = 0、1e6、1e7、1e8 × 讀表方式（一般 const 指標／__ldg）× 演算法優化（無／merge+ctz）
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
X="bin/collatz_cuda -N 1e9 -B 256"
for v in naive persistent; do
    V="--variant $v"; [ $v = persistent ] && V="$V -c 16"
    for opt in none merge,ctz; do
        bench E7 ${v}_M0_$opt $X $V --opt $opt
        for M in 1e6 1e7 1e8; do
            bench E7 ${v}_M${M}_$opt     $X $V -M $M --opt $opt
            bench E7 ${v}_M${M}_${opt}+ldg $X $V -M $M --opt $opt,ldg
        done
    done
done
