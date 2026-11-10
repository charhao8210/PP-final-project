#!/usr/bin/env bash
# 在「有 NVIDIA GPU 的機器」上執行（nova 叢集沒有 GPU），詳細步驟見 docs/GPU_INSTRUCTIONS.md。
#   scripts/gpu_run.sh            全部：環境資訊 → 編譯 → 正確性測試 → E6 → E7 → ncu → 打包
#   scripts/gpu_run.sh test       只做到正確性測試
#   scripts/gpu_run.sh e6|e7|ncu  只跑某一部分（時間限制較短時可以分開跑）
# 結果：results/raw/E6_*.csv、E7_*.csv、ncu_E6.csv，並打包成 results/gpu_<host>_<時間>.tar.gz
set -uo pipefail
cd "$(dirname "$0")/.."
command -v nvcc >/dev/null || { module load cuda 2>/dev/null || true; }
command -v nvcc >/dev/null || [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ] || { echo "找不到 nvcc（試試 module load cuda）"; exit 1; }
WHAT=${1:-all}
mkdir -p results/raw results/logs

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
    echo "[gpu_run] building"
    make cpu cuda ${CUDA_HOME:+CUDA_HOME=$CUDA_HOME} CUDA_ARCH="${CUDA_ARCH:-native}" > results/logs/gpu_build.log 2>&1 \
        || { echo "BUILD FAILED"; tail -20 results/logs/gpu_build.log; exit 1; }
    echo "[gpu_run] correctness tests"
    ONLY=cuda scripts/test.sh 2>&1 | tee results/raw/gpu_test.txt | tail -3
    grep -q "failures: 0" results/raw/gpu_test.txt || { echo "正確性測試沒有全部通過，停止（不拿錯的版本量時間）"; exit 1; }
fi
[ "$WHAT" = all ] || [ "$WHAT" = e6 ]  && { echo "[gpu_run] E6 time"; scripts/exp_E6.sh time; }
[ "$WHAT" = all ] || [ "$WHAT" = e7 ]  && { echo "[gpu_run] E7"; scripts/exp_E7.sh; }
[ "$WHAT" = all ] || [ "$WHAT" = ncu ] && { echo "[gpu_run] E6 ncu"; scripts/exp_E6.sh ncu; }

T=results/gpu_$(hostname -s)_$(date +%Y%m%d_%H%M%S).tar.gz
tar czf "$T" results/raw/E6_* results/raw/E7_* results/raw/ncu_* results/raw/gpu_* results/logs 2>/dev/null
echo "[gpu_run] done → $T（把這個檔案帶回 nova 的專案目錄，解壓：tar xzf $T）"
