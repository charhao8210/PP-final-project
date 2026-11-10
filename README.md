# Rodinia K-means：效能分析、優化與 Pthreads／MPI／CUDA 改寫

平行程式期末專題。研究問題、實驗設計與分工見 `PROMPT_kmeans_final_project.md`（規格）與 `docs/`。

## 目前進度

| 階段 | 狀態 |
|---|---|
| Phase 0：重現 baseline | CPU 部分完成並通過驗證；CUDA ported 版已可編譯，**待在 GPU 機器上執行** |
| Phase 1–5 | 尚未開始 |

## 目錄

```
baseline/original/   Rodinia 3.1 原始碼（不修改）
baseline/ported/     最小移植 + 計時（每項修改見 docs/baseline_porting.md）
common/              kmeans_common.h（I/O、參數、計時、CSV）、datagen.c
serial/              循序參考版（正確性標準答案，double 累加）
tools/verify.py      比對輸出；tools/make_dup_data.py 空群測試資料
scripts/test.sh      make test；scripts/gpu_run.sh 在 GPU 機器上執行
docs/                environment.md、baseline_porting.md、verification.md
```

## 在 nova 叢集上（CPU）

```bash
module load mpi/openmpi/5.0.10          # 之後的 MPI 階段需要
make                                     # 編譯 CPU 版本到 bin/
make test                                # 正確性測試（小資料，約 30 秒）
```

- 家目錄配額只有 4 GB → 資料集預設放 `/srv/nova/scratch/users/pp26s116/kmeans_data`（`make DATA_DIR=...` 可改）。
- Python 工具需要 numpy：`/srv/nova/scratch/users/pp26s116/venv/bin/python`（`scripts/test.sh` 自動使用）。
- 效能量測一律在計算節點上做（`srun -p big ...`，`big`／`little` partition 是 `Exclusive=NODE`）；登入節點只編譯。
- nova 沒有 NVIDIA GPU；`make cuda CUDA_ARCH=sm_80` 只用來檢查 CUDA 程式能否編譯（nvcc 12.6 裝在 scratch）。

## 在 GPU 機器上

```bash
git clone <repo> && cd <repo>
python3 -m pip install --user numpy      # verify.py 需要
scripts/gpu_run.sh                       # 環境資訊 + 編譯 + 正確性測試 + PCIe 頻寬 + 計時 smoke test
# → results/gpu_<host>_<時間>.tar.gz，帶回 nova
```

nvcc 版本 < 11.6 時不支援 `-arch=native`，請指定 `CUDA_ARCH=sm_XX`；CUDA 不在 `/usr/local/cuda` 時指定 `CUDA_HOME=...`。

## 共同介面

所有我們寫的版本：`-i 檔案 -k K [-t threshold] [-I 固定輪數] [-T threads] [-B block] [-o 輸出] [--variant 名稱] [-q]`。
原版 ported 保留原本的參數，另外加上 `-I`（固定迭代）與 `-O`（驗證輸出）。

每次執行最後印一行 `CSV,...`，欄位：

```
impl,variant,N,D,K,threads,ranks,block,iters,total_s,per_iter_ms,kernel_ms,h2d_ms,d2h_ms,cpu_reduce_ms,comm_ms,io_s,checksum,setup_s
```

各段時間為每輪平均（ms）；不適用填 -1；`io_s` 與 `setup_s`（一次性設定，例如資料搬上 GPU）不算進 `total_s`。
`setup_s` 是規格 §6.3 之外新增的最後一欄。
