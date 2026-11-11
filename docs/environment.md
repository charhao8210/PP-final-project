# 實驗環境

> 偵測日期：2026-11-10（CPU）、2026-11-11（GPU）。

## 1. CPU 叢集：nova（課程伺服器）

| 項目 | 內容 |
|---|---|
| 登入節點 | `nova-head`（只編譯與跑小型正確性測試；**不在登入節點量測效能**；登入節點 `perf_event_paranoid=4`，無法用 perf） |
| 計算節點 | `nova-c[01-07]`，共 7 台，Slurm，每個 job 最長 2 小時 |
| CPU | AMD Ryzen AI 7 350 w/ Radeon 860M，每節點 1 socket、8 核，**SMT 關閉** |
| 異質核心 | **CPU 0、2、4、6 = Zen 5（max 5.09 GHz）**；**CPU 1、3、5、7 = Zen 5c（max 3.51 GHz）** |
| ISA | AVX2、AVX-512F、FMA |
| Cache | L1d 48 KiB/核、L2 1 MiB/核、L3 16 MiB（共用） |
| 記憶體 | 30 GiB／節點，1 個 NUMA node |
| 網路 | 1 GbE（無 InfiniBand）；Open MPI 走 `btl/tcp`，節點內 `btl/sm` |
| OS | Ubuntu 24.04.2 LTS，kernel 7.0.0 |
| perf | 7.0.12；計算節點 `perf_event_paranoid=-1`，可用 `perf stat` |

Slurm partitions：`mixed`（預設，非獨占）；`big`／`little`（最多 2 節點，`Exclusive=NODE`，單機效能實驗用這兩個）。

> 大小核對實驗的影響：block 分配即使每個執行緒的工作量相同，跑在 Zen 5c 上的執行緒也會比較慢。
> 所有 Pthreads／hybrid 實驗都要記錄綁核方式（`CZ_PIN`）。

## 2. 工具

| 工具 | 版本 | 取得方式 |
|---|---|---|
| gcc | 13.3.0 | 系統 |
| Open MPI | 5.0.10 | `module load mpi/openmpi/5.0.10` |
| nvcc | 12.6.85（**只用於編譯檢查**，`make cuda-check`） | NVIDIA redist 壓縮檔，解壓在 `/srv/nova/scratch/users/pp26s116/cuda-12.6` |
| Nsight Systems／Compute | 2026.1.3／2026.2.1 | `module load profiler/...`（叢集沒有 GPU，只能開啟報告） |
| Python | 3.12.3；numpy 在 `/srv/nova/scratch/users/pp26s116/venv` | |

家目錄配額 4 GB；大檔案（steps_dump 輸出、profiling 報告）放 `/srv/nova/scratch/users/pp26s116/`。

## 3. GPU 平台（另一台機器）

nova 叢集沒有 NVIDIA GPU。CUDA 在另一台機器上以 `scripts/gpu_run.sh` 執行：

| 項目 | 內容 |
|---|---|
| GPU 型號 | NVIDIA GeForce RTX 5090（Blackwell，sm_120），170 個 SM，32 GB，max SM clock 3105 MHz |
| Driver／CUDA | driver 595.91.07（CUDA 13.2）；nvcc 13.3（`module load cuda`），編譯用 `-arch=sm_120` |
| Host CPU | AMD EPYC 9654 96-Core |
| OS | Ubuntu 26.04.1 LTS，kernel 7.0.0；gcc 15.2 |
| Profiler | Nsight Compute（`ncu`，有權限，可量 warp 執行效率） |
| Slurm（QOS `pp26s`） | 每個 job 最多 **5 分鐘**、同時最多 2 個 job、每張 GPU 最多 **2 顆 CPU**；`--gres=gpu:nvidia:1` |

完整的 `nvidia-smi`、`lscpu` 輸出在 `results/raw/gpu_environment.txt`。
