#!/usr/bin/env bash
# 在「有 NVIDIA GPU 的機器」上執行（nova 叢集沒有 GPU）。
# 產生 results/gpu_<host>_<時間>.tar.gz，帶回 nova 後解壓到 results/ 即可。
#
# 需求：nvcc（>= 11.6，才支援 -arch=native）、gcc、make、python3 + numpy
# 用法：
#   scripts/gpu_run.sh                 # 預設：環境資訊 + 編譯 + 正確性測試 + 計時 smoke test
#   DATA_DIR=/big/disk scripts/gpu_run.sh
#   CUDA_ARCH=sm_86 scripts/gpu_run.sh # nvcc 太舊不支援 native 時手動指定
set -uo pipefail
cd "$(dirname "$0")/.."
export DATA_DIR=${DATA_DIR:-$PWD/data}
export PY=${PY:-python3}
HOST=$(hostname -s)
STAMP=$(date +%Y%m%d_%H%M%S)
R=results/gpu_${HOST}_${STAMP}
mkdir -p "$R" "$DATA_DIR"
log() { echo "[gpu_run] $*" | tee -a "$R/run.log"; }

# 0. 前置檢查
command -v nvcc >/dev/null || [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ] || { echo "找不到 nvcc"; exit 1; }
$PY -c "import numpy" 2>/dev/null || { echo "需要 numpy：$PY -m pip install --user numpy"; exit 1; }

# 1. 環境資訊（寫進 docs/environment.md §4）
log "collecting environment"
{
    echo "### nvidia-smi"; nvidia-smi
    echo "### nvidia-smi -q (部分)"; nvidia-smi -q | grep -E "Product Name|Product Architecture|Driver Version|CUDA Version|PCIe Generation|Link Width|Max Clocks|Graphics|Memory  |Bus Id"
    echo "### nvcc"; (nvcc --version || "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --version)
    echo "### lscpu"; lscpu
    echo "### free"; free -h
    echo "### gcc"; gcc --version | head -1
    echo "### uname"; uname -a; cat /etc/os-release 2>/dev/null | head -2
    echo "### nsys / ncu"; (nsys --version; ncu --version) 2>&1
} > "$R/environment.txt" 2>&1

# 2. 編譯
log "building (CUDA_ARCH=${CUDA_ARCH:-native})"
if ! make all cuda ${CUDA_HOME:+CUDA_HOME=$CUDA_HOME} CUDA_ARCH="${CUDA_ARCH:-native}" > "$R/build.log" 2>&1; then
    log "BUILD FAILED — see $R/build.log"; tail -20 "$R/build.log"
fi

# 3. 正確性測試（只測 GPU 版本；CPU 版本在 nova 上測）
log "correctness tests"
IMPLS="baseline_cuda" scripts/test.sh > "$R/test_cuda.txt" 2>&1
log "test exit code $? : $(tail -1 "$R/test_cuda.txt")"

# 4. PCIe 頻寬（RQ1 理論估算要用）—— 用 CUDA 內建的 bandwidthTest 不一定有裝，自己量
log "PCIe bandwidth"
cat > "$R/bw.cu" <<'EOF'
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    int lin = 0, cc_major = 0, cc_minor = 0, smem = 0, cmem = 0;
    cudaDeviceGetAttribute(&lin, cudaDevAttrMaxTexture1DLinearWidth, 0);
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    cudaDeviceGetAttribute(&cmem, cudaDevAttrTotalConstantMemory, 0);
    fprintf(stderr, "ATTR,cc=%d.%d,maxTexture1DLinear=%d,maxSmemPerBlockOptin=%d,constMem=%d\n",
            cc_major, cc_minor, lin, smem, cmem);
    const size_t sizes[] = {4u << 10, 400u << 10, 4u << 20, 40u << 20, 400u << 20};
    for (size_t bytes : sizes) for (int pinned = 0; pinned < 2; pinned++) {
        void *h, *d; cudaMalloc(&d, bytes);
        if (pinned) cudaMallocHost(&h, bytes); else h = malloc(bytes);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int dir = 0; dir < 2; dir++) {
            float best = 1e30f;
            for (int r = 0; r < 10; r++) {
                cudaEventRecord(a);
                if (dir == 0) cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
                else          cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost);
                cudaEventRecord(b); cudaEventSynchronize(b);
                float ms; cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
            }
            printf("BW,%s,%s,%zu,%.4f,%.3f\n", dir ? "D2H" : "H2D", pinned ? "pinned" : "pageable",
                   bytes, best, bytes / best / 1e6);
        }
        if (pinned) cudaFreeHost(h); else free(h);
        cudaFree(d);
    }
    return 0;
}
EOF
echo "BW,dir,mem,bytes,best_ms,GB_per_s" > "$R/pcie_bw.csv"
NVCC_BIN=$(command -v nvcc || echo "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc")
$NVCC_BIN -O2 -o "$R/bw" "$R/bw.cu" && "$R/bw" >> "$R/pcie_bw.csv" 2> "$R/device_attr.txt"; rm -f "$R/bw"

# 5. 計時 smoke test：原版 CUDA，N=1e6、D=34、K=5、固定 50 輪；1 次 warm-up + 5 次
log "timing smoke test"
F=$DATA_DIR/rnd_1e6_d34.bin
[ -f "$F" ] || bin/datagen 1000000 34 5 8 100 "$F"
echo "run,$(sed -n 's/^#define KM_CSV_HEADER "\(.*\)"/\1/p' common/kmeans_common.h)" > "$R/smoke.csv"
for run in 0 1 2 3 4 5; do
    out=$(bin/baseline_cuda -i "$F" -b -n 5 -m 5 -I 50 2>>"$R/run.log" | grep '^CSV,')
    [ $run -gt 0 ] && echo "$run,${out#CSV,}" >> "$R/smoke.csv"
done
cat "$R/smoke.csv" | tee -a "$R/run.log"

# 6. 打包
tar czf "results/gpu_${HOST}_${STAMP}.tar.gz" "$R"
log "done → results/gpu_${HOST}_${STAMP}.tar.gz （請把這個檔案帶回 nova）"
