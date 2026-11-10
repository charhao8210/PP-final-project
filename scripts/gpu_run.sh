#!/usr/bin/env bash
# 在「有 NVIDIA GPU 的機器」上執行（nova 叢集沒有 GPU）。
# 目前範圍：環境資訊 + 編譯 + CUDA 正確性測試。效能實驗（E6、E7）之後再加入。
# 產生 results/gpu_<host>_<時間>.tar.gz，帶回 nova。
#
# 需求：nvcc（>= 11.6 才支援 -arch=native，否則指定 CUDA_ARCH=sm_XX）、gcc、make、python3
set -uo pipefail
cd "$(dirname "$0")/.."
HOST=$(hostname -s)
STAMP=$(date +%Y%m%d_%H%M%S)
R=results/gpu_${HOST}_${STAMP}
mkdir -p "$R"

{
    echo "### nvidia-smi"; nvidia-smi
    echo "### nvidia-smi -q"; nvidia-smi -q | grep -E "Product Name|Product Architecture|Driver Version|CUDA Version|Max Clocks|Graphics|SM  "
    echo "### nvcc"; ${CUDA_HOME:+$CUDA_HOME/bin/}nvcc --version
    echo "### lscpu"; lscpu
    echo "### gcc"; gcc --version | head -1
    echo "### os"; uname -a; head -2 /etc/os-release 2>/dev/null
    echo "### nsys / ncu"; (nsys --version; ncu --version) 2>&1
} > "$R/environment.txt" 2>&1

echo "[gpu_run] building"
make cpu cuda ${CUDA_HOME:+CUDA_HOME=$CUDA_HOME} CUDA_ARCH="${CUDA_ARCH:-native}" > "$R/build.log" 2>&1 \
    || { echo "BUILD FAILED"; tail -20 "$R/build.log"; }

echo "[gpu_run] correctness tests (CUDA)"
ONLY=cuda FULL=${FULL:-0} scripts/test.sh 2>&1 | tee "$R/test_cuda.txt" | tail -5

tar czf "results/gpu_${HOST}_${STAMP}.tar.gz" "$R"
echo "[gpu_run] done → results/gpu_${HOST}_${STAMP}.tar.gz"
