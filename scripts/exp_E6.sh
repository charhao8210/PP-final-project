#!/usr/bin/env bash
# E6：GPU 分歧（RQ5）—— N = 1e9，不記憶化。在 GPU 機器上由 scripts/gpu_run.sh 呼叫。
#   time：C1 naive vs C2 persistent（batch = 1、4、16、64）× block = 64、128、256、512、1024
#         time_B<block>：只跑一種 block 大小
#   ncu ：用 Nsight Compute 量實際的 warp 執行效率（每個指令平均有幾個 thread 在做事）與指令數。
#         ncu 很慢，所以用 N = 1e7；結果寫到 results/raw/ncu_E6.csv
source "$(dirname "$0")/lib.sh" 2>/dev/null || source scripts/lib.sh
X="bin/collatz_cuda -N 1e9"
case ${1:-} in
time|time_B*)   # time_B256 只跑 block = 256（gpu4 每個 job 只有 5 分鐘，所以可以分開跑）
    Bs="64 128 256 512 1024"; [ "$1" != time ] && Bs=${1#time_B}
    for B in $Bs; do
        bench E6 naive_B$B $X --variant naive -B $B
        for c in 1 4 16 64; do bench E6 persistent_c${c}_B$B $X --variant persistent -c $c -B $B; done
    done ;;
ncu)
    command -v ncu >/dev/null || { echo "ncu not found, skip"; exit 0; }
    METRICS=smsp__thread_inst_executed_per_inst_executed.ratio,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum
    out=results/raw/ncu_E6.csv
    : > "$out"
    for cfg in "naive|--variant naive" "persistent_c1|--variant persistent -c 1" "persistent_c16|--variant persistent -c 16" \
               "naive_merge_ctz|--variant naive --opt merge,ctz" "naive_M1e6|--variant naive -M 1e6"; do
        IFS='|' read -r name args <<< "$cfg"
        # shellcheck disable=SC2086
        if ncu --csv --metrics $METRICS bin/collatz_cuda -N 1e7 $args -q > results/logs/ncu_$name.csv 2> results/logs/ncu_$name.err; then
            grep -v '^==' results/logs/ncu_$name.csv | sed "s/^/\"$name\",/" >> "$out"
        else
            echo "ncu failed for $name (see results/logs/ncu_$name.err; may need GPU profiling permission)"
        fi
    done ;;
*) echo "usage: $0 time|time_B<block>|ncu"; exit 1 ;;
esac
