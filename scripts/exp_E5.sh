#!/usr/bin/env bash
# E5：MPI（RQ4）—— 需要 2 台節點：sbatch -p mixed -N2 --ntasks-per-node=8 --exclusive -t 10 scripts/exp_E5.sh <part>
#   strong：M1 block、M2 cyclic（chunk 4096）、M3 master-worker（chunk 1e5，master 只負責分配；P = 1 時 master 自己算全部）
#           × P = 1、2、4、8（1 台，rank 先綁大核）、16（2 台）；N = 2e8，不記憶化
#   weak_block／weak_master：每個 rank 5e7 個數字（N = P × 5e7），M1 與 M3
#   mw：    M3 的 chunk 掃描（1e3–1e7）× master 是否計算；P = 16，N = 1e9
#   memo：  三種分散式記憶化 + shared；M1，N = 1e9，M = 1e8；P = 8（1 台）與 16（2 台）
#   hybrid：16 顆 CPU 的組合 16×1、4×4、2×8；memo = none、shared、local；N = 1e9，M = 1e8
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
X=bin/collatz_mpi
H=$(hostname)
# 用 srun 啟動（UCX 版 Open MPI，同 hw2），rank 綁核：
one_node() {   # 單台 P 個 rank，依序綁到「4 大核 → 4 小核」
    local P=$1; shift
    srun -N1 -w "$H" -n"$P" -c$((8 / P)) --mpi=pmix --cpu-bind=map_cpu:$BIGFIRST "$@"
}
two_node() {   # 兩台，共 P 個 rank、每個 rank pe 顆核心；每台的核心平均分給各 rank（每個 rank 大小核各半）
    local P=$1 pe=$2; shift 2
    local bind
    case $pe in
    1) bind=map_cpu:$BIGFIRST ;;
    4) bind=mask_cpu:0x0f,0xf0 ;;
    8) bind=mask_cpu:0xff ;;
    esac
    srun -N2 -n"$P" --ntasks-per-node=$((P / 2)) -c"$pe" --mpi=pmix --cpu-bind=$bind "$@"
}
run_P() {   # P <= 8 用一台，16 用兩台
    local P=$1; shift
    if [ "$P" -le 8 ]; then one_node "$P" "$@"; else two_node "$P" 1 "$@"; fi
}
case ${1:-} in
strong_block|strong_cyclic|strong_master)
    case $1 in
    strong_block)  A="-s block" ;;
    strong_cyclic) A="-s cyclic -c 4096" ;;
    strong_master) A="-s dynamic -c 100000" ;;   # master 也計算會讓 worker 排隊等它（見 mw_work vs mw_nowork）
    esac
    for P in 1 2 4 8 16; do bench E5 ${1}_P$P run_P $P $X -N 2e8 $A; done
    detail E5 run_P 16 $X -N 2e8 $A
    detail E5 run_P 8 $X -N 2e8 $A ;;
weak_block)
    for P in 1 2 4 8 16; do bench E5 weak_block_P$P run_P $P $X -N $((P * 50000000)) -s block; done ;;
weak_master)
    for P in 1 2 4 8 16; do bench E5 weak_master_P$P run_P $P $X -N $((P * 50000000)) -s dynamic -c 100000; done ;;
mw_work|mw_nowork)
    W=; [ $1 = mw_work ] && W=--master-works
    for c in ${CHUNKS:-1000 10000 100000 1000000 10000000}; do bench E5 mw_c${c}_${1#mw_} two_node 16 1 $X -N 1e9 -s dynamic -c $c $W; done ;;
memo_P8)
    for v in none local bcast shared; do bench E5 memo_${v}_P8 one_node 8 $X -N 1e9 -M 1e8 -s block --variant $v; done ;;
memo_P16)
    for v in none local bcast shared; do bench E5 memo_${v}_P16 two_node 16 1 $X -N 1e9 -M 1e8 -s block --variant $v; done ;;
hybrid)
    for v in none shared local; do
        bench E5 hybrid_${v}_16x1 two_node 16 1 $X -N 1e9 -M 1e8 -s block --variant $v -T 1
        bench E5 hybrid_${v}_4x4  two_node 4 4  $X -N 1e9 -M 1e8 -s block --variant $v -T 4
        bench E5 hybrid_${v}_2x8  two_node 2 8  $X -N 1e9 -M 1e8 -s block --variant $v -T 8
    done ;;
*) echo "usage: $0 strong_block|strong_cyclic|strong_master|weak_block|weak_master|mw_work|mw_nowork|memo_P8|memo_P16|hybrid"; exit 1 ;;
esac
