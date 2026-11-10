# 實驗共用函式（由 scripts/exp_E*.sh source）
#
# 每個 part 寫自己的檔案 results/raw/<實驗>_<part>.csv（多個 job 同時跑時不會互相寫到同一個檔案），
# 畫圖時再合併。
#
# bench <實驗> <設定名稱> <指令...>
#   1 次 warm-up（不記錄）+ REPS 次正式量測（預設 5）。每次程式最後印的 CSV 行加上「實驗,設定,第幾次」。correct 欄位不是 OK 時印警告（這筆時間之後不會被採用）。
# detail <實驗> <指令...>
#   額外跑一次，加上 -D 把每個執行緒／rank 的明細寫到 results/raw/detail_<實驗>_<part>.csv
# perfstat <實驗> <設定名稱> <指令...>
#   用 perf stat 量 cycles、instructions、cache 事件，寫到 results/raw/perf_<實驗>_<part>.csv
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT"
mkdir -p results/raw results/logs
PART=${1:-all}
[ "$PART" = biglittle ] && PART=biglittle_${SLURM_JOB_PARTITION:-x}
REPS=${REPS:-5}
HEADER=$(sed -n 's/^#define CZ_CSV_HEADER "\(.*\)"/\1/p' common/collatz_common.h)
source scripts/mpi_env.sh

log() { echo "[$(date +%H:%M:%S)] $*"; }

bench() {
    local exp=$1 cfg=$2; shift 2
    local out=results/raw/${exp}_$PART.csv
    [ -f "$out" ] || echo "exp,config,rep,$HEADER" > "$out"
    for rep in $(seq 0 "$REPS"); do
        local line
        line=$("$@" -q 2>>"results/logs/${exp}_$PART.err" | grep '^CSV,')
        if [ -z "$line" ]; then log "FAILED: $cfg ($*)"; return; fi
        [ "$rep" -eq 0 ] && continue
        echo "$exp,$cfg,$rep,${line#CSV,}" >> "$out"
        case "$line" in *,OK) ;; *) log "WARNING: not OK: $cfg -> ${line##*,}" ;; esac
    done
    log "$exp $cfg done"
}

detail() {
    local exp=$1; shift
    "$@" -q -D "results/raw/detail_${exp}_$PART.csv" >/dev/null 2>>"results/logs/${exp}_$PART.err"
}

perfstat() {
    local exp=$1 cfg=$2; shift 2
    local out=results/raw/perf_${exp}_$PART.csv
    [ -f "$out" ] || echo "exp,config,event,count" > "$out"
    perf stat -x, -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses \
        -o "results/logs/perf_$PART.tmp" "$@" -q >/dev/null 2>>"results/logs/${exp}_$PART.err"
    grep -v '^#' "results/logs/perf_$PART.tmp" | awk -F, -v e="$exp" -v c="$cfg" 'NF>3 && $1!="" {print e","c","$3","$1}' >> "$out"
}

# 綁核順序：先 4 個大核（Zen 5），再 4 個小核（Zen 5c）
BIGFIRST=0,2,4,6,1,3,5,7
