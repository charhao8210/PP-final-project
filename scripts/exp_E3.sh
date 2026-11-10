#!/usr/bin/env bash
# E3：記憶化設計（RQ2）—— N = 5e8，M = 1e8（200 MB，遠大於 16 MB 的 L3），dynamic、chunk 4096
#   t1a／t1b：T1（不記憶化）執行緒 1／2、4、6、8
#   memo_<版本>：T2 private、T3 shared、T4 twophase × 執行緒 1、2、4、6、8
#   perf：8 執行緒下四種設計的 perf stat（cycles、instructions、cache 事件）
# 用法：sbatch -p mixed -N1 -n1 -c8 -t 10 scripts/exp_E3.sh memo_shared
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
N=5e8
M=1e8
P="bin/collatz_pthread -N $N -M $M -s dynamic -c 4096"
export CZ_PIN=$BIGFIRST
case ${1:-} in
t1a) bench E3 none_T1 $P --variant none -T 1 ;;
t1b) for T in 2 4 6 8; do bench E3 none_T$T $P --variant none -T $T; done ;;
memo_private|memo_shared|memo_twophase)
    v=${1#memo_}
    for T in 1 2 4 6 8; do bench E3 ${v}_T$T $P --variant $v -T $T; done ;;
perf)
    for v in none private shared twophase; do perfstat E3 ${v}_T8 $P --variant $v -T 8; done
    for v in none shared; do perfstat E3 ${v}_T1 $P --variant $v -T 1; done ;;
*) echo "usage: $0 t1a|t1b|memo_private|memo_shared|memo_twophase|perf"; exit 1 ;;
esac
