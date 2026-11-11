#!/usr/bin/env bash
# E1：演算法優化拆解（RQ6 循序部分）—— 單執行緒，綁在大核 CPU 0
#   s0     ：N=1e8 的 s0、s0 無溢位檢查
#   s0opt  ：N=1e8 的 s0+merge、s0+ctz、s0+merge+ctz（不記憶化，只加演算法優化）
#   memo   ：N=1e8 的 s1、s1+merge、s1+ctz、s2、s2 無溢位檢查、s3（k = 4／8／12／16）
#   M1e6／M1e7／M1e8：N=1e9 的 s2，記憶化表大小 M（M1e8 另外跑 s3）
#   branch ：perf stat 量分支預測失敗（解釋為什麼「指令較多」的版本反而較快）
#   memoperf：perf stat 量有記憶化時 ctz 的 cache miss（解釋為什麼 S1 + ctz 比 S1 慢）
# 用法：sbatch -p big -N1 -n1 -c4 -t 10 scripts/exp_E1.sh s0
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
S="taskset -c 0 bin/collatz_serial"
case ${1:-} in
s0)
    bench E1 s0            $S -N 1e8 --variant s0
    bench E1 s0_nocheck    taskset -c 0 bin/collatz_serial_nocheck -N 1e8 --variant s0 ;;
s0opt)
    bench E1 s0+merge      $S -N 1e8 --variant s0 --opt merge
    bench E1 s0+ctz        $S -N 1e8 --variant s0 --opt ctz
    bench E1 s0+merge+ctz  $S -N 1e8 --variant s0 --opt merge,ctz ;;
memo)
    bench E1 s1            $S -N 1e8 --variant s1
    bench E1 s1+merge      $S -N 1e8 --variant s1 --opt merge
    bench E1 s1+ctz        $S -N 1e8 --variant s1 --opt ctz
    bench E1 s2            $S -N 1e8 --variant s2
    bench E1 s2_nocheck    taskset -c 0 bin/collatz_serial_nocheck -N 1e8 --variant s2
    for k in 4 8 12 16; do bench E1 s3_k$k $S -N 1e8 --variant s3 --opt merge,ctz,ktable=$k; done ;;
M1e6|M1e7|M1e8)
    M=${1#M}
    bench E1 s2_N1e9_M$M $S -N 1e9 --variant s2 -M $M
    [ "$M" = 1e8 ] && bench E1 s3_N1e9_M1e8 $S -N 1e9 --variant s3 -M 1e8 ;;
branch)
    export PERF_EVENTS=cycles,instructions,branches,branch-misses
    perfstat E1 s0            $S -N 1e8 --variant s0
    perfstat E1 s0_nocheck    taskset -c 0 bin/collatz_serial_nocheck -N 1e8 --variant s0
    perfstat E1 s0+merge      $S -N 1e8 --variant s0 --opt merge
    perfstat E1 s0+ctz        $S -N 1e8 --variant s0 --opt ctz
    perfstat E1 s0+merge+ctz  $S -N 1e8 --variant s0 --opt merge,ctz
    perfstat E1 s1            $S -N 1e8 --variant s1
    perfstat E1 s2            $S -N 1e8 --variant s2
    perfstat E1 s2_nocheck    taskset -c 0 bin/collatz_serial_nocheck -N 1e8 --variant s2
    perfstat E1 s3_k12        $S -N 1e8 --variant s3 ;;
memoperf)
    export PERF_EVENTS=cycles,instructions,branch-misses,L1-dcache-load-misses,cache-misses
    perfstat E1 s1        $S -N 1e8 --variant s1
    perfstat E1 s1+merge  $S -N 1e8 --variant s1 --opt merge
    perfstat E1 s1+ctz    $S -N 1e8 --variant s1 --opt ctz
    perfstat E1 s2        $S -N 1e8 --variant s2 ;;
*) echo "usage: $0 s0|s0opt|memo|M1e6|M1e7|M1e8|branch|memoperf"; exit 1 ;;
esac
