#!/usr/bin/env bash
# 在「有 NVIDIA GPU 的機器」上執行（nova 叢集沒有 GPU），詳細步驟見 docs/GPU_INSTRUCTIONS.md。
#   scripts/gpu_run.sh build       編譯（不需要 GPU job，在登入的 shell 直接跑）
#   scripts/gpu_run.sh test        環境資訊 + 正確性測試
#   scripts/gpu_run.sh e6_B64 …    E6 只跑一種 block 大小（64、128、256、512、1024）
#   scripts/gpu_run.sh e7_naive_none｜e7_naive_mergectz｜e7_persistent_none｜e7_persistent_mergectz
#   scripts/gpu_run.sh ncu         Nsight Compute
#   scripts/gpu_run.sh e6｜e7｜all 一次跑完（每個 job 時間夠長時才用）
#   gpu4 的 QOS：每個 job 最多 5 分鐘、每張 GPU 最多 2 顆 CPU，所以要一段一段送（見 GPU_INSTRUCTIONS.md）
# 結果：results/raw/E6_*.csv、E7_*.csv、ncu_E6.csv，並打包成 results/gpu_<host>_<時間>.tar.gz
set -uo pipefail
cd "$(dirname "$0")/.."
command -v nvcc >/dev/null || { module load cuda 2>/dev/null || true; }
command -v nvcc >/dev/null || [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ] || { echo "找不到 nvcc（試試 module load cuda）"; exit 1; }
# Makefile 預設 CUDA 在 /usr/local/cuda；用 module 載入時改用 nvcc 所在的目錄
[ -z "${CUDA_HOME:-}" ] && command -v nvcc >/dev/null && CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
export CUDA_HOME
WHAT=${1:-all}
mkdir -p results/raw results/logs

if [ "$WHAT" = all ] || [ "$WHAT" = build ] || [ ! -x bin/collatz_cuda ]; then
    echo "[gpu_run] building (CUDA_ARCH=${CUDA_ARCH:-sm_120})"
    make cpu cuda CUDA_HOME="$CUDA_HOME" CUDA_ARCH="${CUDA_ARCH:-sm_120}" > results/logs/gpu_build.log 2>&1 \
        || { echo "BUILD FAILED"; tail -20 results/logs/gpu_build.log; exit 1; }
    [ "$WHAT" = build ] && { echo "[gpu_run] build OK"; exit 0; }
fi

if [ "$WHAT" = all ] || [ "$WHAT" = test ]; then
    {
        echo "### nvidia-smi"; nvidia-smi
        echo "### nvidia-smi -q"; nvidia-smi -q | grep -E "Product Name|Product Architecture|Driver Version|CUDA Version|Max Clocks|Graphics|SM  "
        echo "### nvcc"; nvcc --version 2>/dev/null || "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --version
        echo "### lscpu"; lscpu
        echo "### gcc"; gcc --version | head -1
        echo "### os"; uname -a; head -2 /etc/os-release 2>/dev/null
        echo "### ncu"; ncu --version 2>&1
    } > results/raw/gpu_environment.txt 2>&1
    echo "[gpu_run] correctness tests"
    ONLY=cuda scripts/test.sh 2>&1 | tee results/raw/gpu_test.txt | tail -3
    grep -q "failures: 0" results/raw/gpu_test.txt || { echo "正確性測試沒有全部通過，停止（不拿錯的版本量時間）"; exit 1; }
fi
case $WHAT in
all)  scripts/exp_E6.sh time; scripts/exp_E7.sh; scripts/exp_E6.sh ncu ;;
e6)   scripts/exp_E6.sh time ;;
e6_B*) scripts/exp_E6.sh "time_${WHAT#e6_}" ;;
e7)   scripts/exp_E7.sh ;;
e7_*) scripts/exp_E7.sh "${WHAT#e7_}" ;;
ncu)  scripts/exp_E6.sh ncu ;;
test) ;;
*) echo "unknown part: $WHAT"; exit 1 ;;
esac

T=results/gpu_$(hostname -s)_$(date +%Y%m%d_%H%M%S).tar.gz
tar czf "$T" results/raw/E6_* results/raw/E7_* results/raw/ncu_* results/raw/gpu_* results/logs 2>/dev/null
echo "[gpu_run] done → $T（把這個檔案帶回 nova 的專案目錄，解壓：tar xzf $T）"
