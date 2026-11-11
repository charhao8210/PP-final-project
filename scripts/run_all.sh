#!/usr/bin/env bash
# 一鍵重跑所有 CPU 實驗（E1–E5、E8），結果寫到 results/raw/，最後畫圖。
# 每個 job 都在 10 分鐘內（QOS pp_student 的上限）；同時最多 2 個 job、最多 20 個排隊，
# 所以這裡等排隊數少於 18 才送下一個。整體約需 1.5–2 小時。
# 用法（在專案根目錄）：nohup scripts/run_all.sh > results/logs/run_all.log 2>&1 &
#   只跑部分：scripts/run_all.sh E2 E4
set -uo pipefail
cd "$(dirname "$0")/.."
make -s all || exit 1
mkdir -p results/logs
WANT=" ${*:-E1 E2 E3 E4 E5 E8} "

ONE_BIG="-p big -N1 -n1 -c4"            # 獨占節點；E1 用 taskset 綁 CPU 0（批次腳本本身看得到 8 核）
ONE_NODE="-p mixed -N1 -n1 -c8"         # 整台 8 核
TWO_NODE="-p mixed -N2 --ntasks-per-node=8 --exclusive"

JOBS=(
  "E1|$ONE_BIG|s0"        "E1|$ONE_BIG|s0opt"     "E1|$ONE_BIG|memo"
  "E1|$ONE_BIG|M1e6"      "E1|$ONE_BIG|M1e7"      "E1|$ONE_BIG|M1e8"      "E1|$ONE_BIG|branch"      "E1|$ONE_BIG|memoperf"
  "E2|$ONE_NODE|chunk"    "E2|$ONE_NODE|scale_block" "E2|$ONE_NODE|scale_cyclic" "E2|$ONE_NODE|scale_dynamic"
  "E2|$ONE_NODE|perf"     "E2|$ONE_NODE|biglittle"
  "E3|$ONE_NODE|t1a"      "E3|$ONE_NODE|t1b"      "E3|$ONE_NODE|memo_private"
  "E3|$ONE_NODE|memo_shared" "E3|$ONE_NODE|memo_twophase" "E3|$ONE_NODE|perf"
  "E4|$ONE_NODE|all"
  "E5|$TWO_NODE|strong_block" "E5|$TWO_NODE|strong_cyclic" "E5|$TWO_NODE|strong_master"
  "E5|$TWO_NODE|weak_block" "E5|$TWO_NODE|weak_master" "E5|$TWO_NODE|mw_work"  "E5|$TWO_NODE|mw_nowork"
  "E5|$TWO_NODE|memo_P8"  "E5|$TWO_NODE|memo_P16" "E5|$TWO_NODE|hybrid"
  "E8|$ONE_NODE|cpu"      "E8|$TWO_NODE|two_node"
)

for j in "${JOBS[@]}"; do
    IFS='|' read -r exp opts part <<< "$j"
    [[ $WANT == *" $exp "* ]] || continue
    while [ "$(squeue -h -u "$USER" | wc -l)" -ge 18 ]; do sleep 30; done
    # shellcheck disable=SC2086
    sbatch $opts -t 10 -J "${exp}_$part" -o "results/logs/%x_%j.out" "scripts/exp_$exp.sh" "$part"
done
echo "all submitted; waiting for jobs to finish"
while [ "$(squeue -h -u "$USER" | wc -l)" -gt 0 ]; do sleep 60; done
echo "all jobs finished $(date)"
/srv/nova/scratch/users/pp26s116/venv/bin/python tools/plot_results.py || python3 tools/plot_results.py
