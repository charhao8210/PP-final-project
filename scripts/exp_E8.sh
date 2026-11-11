#!/usr/bin/env bash
# E8：最佳組合（RQ6）—— N = 1e9、M = 1e8，把最好的演算法優化（k 步查表）和最好的平行設計放在一起
#   cpu     ：1 台。單核 S2、S3（k = 16，綁大核 CPU 0）；8 執行緒 T3 shared（dynamic，chunk 65536）× merge+ctz／merge／merge+ctz+k = 16
#   two_node：2 台 16 核，hybrid 2 rank × 8 執行緒 + local 表 × {merge+ctz, + k 步查表（k = 12、16）}
# 循序的對照組（S2、S3 k = 12，N = 1e9、M = 1e8）也在 E1 的 M1e8 part。
# 用法：sbatch -p mixed -N2 --ntasks-per-node=8 --exclusive -t 10 scripts/exp_E8.sh two_node
#       sbatch -p mixed -N1 -n1 -c8 -t 10 scripts/exp_E8.sh cpu
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
A="-N 1e9 -M 1e8"
case ${1:-} in
two_node)
    X="bin/collatz_mpi $A -s block --variant local -T 8"
    run() { srun -N2 -n2 --ntasks-per-node=1 -c8 --mpi=pmix --cpu-bind=mask_cpu:0xff "$@"; }
    bench E8 hybrid_2x8      run $X
    bench E8 hybrid_2x8_k12  run $X --opt merge,ctz,ktable=12
    bench E8 hybrid_2x8_k16  run $X --opt merge,ctz,ktable=16 ;;
cpu)
    bench E8 serial_s2           taskset -c 0 bin/collatz_serial $A --variant s2
    bench E8 serial_s3_k16       taskset -c 0 bin/collatz_serial $A --variant s3 --opt merge,ctz,ktable=16
    export CZ_PIN=$BIGFIRST
    T="bin/collatz_pthread $A --variant shared -T 8 -s dynamic -c 65536"
    bench E8 T3_T8_merge_ctz     $T --opt merge,ctz
    bench E8 T3_T8_merge         $T --opt merge
    bench E8 T3_T8_ktable16      $T --opt merge,ctz,ktable=16 ;;
*) echo "usage: $0 cpu|two_node"; exit 1 ;;
esac
