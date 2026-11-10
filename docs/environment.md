# 實驗環境

> 偵測日期：2026-11-10。所有數據都在下列平台量測；GPU 平台另外記錄於本文件最後一節（待補）。

## 1. CPU 叢集：nova（課程伺服器）

| 項目 | 內容 |
|---|---|
| 登入節點 | `nova-head`（只用來編譯；**不在登入節點量測**，且登入節點 `perf_event_paranoid=4`，無法用 perf） |
| 計算節點 | `nova-c[01-07]`，共 7 台，Slurm 管理，每個 job 最長 2 小時 |
| CPU | AMD Ryzen AI 7 350 w/ Radeon 860M（每節點 1 socket，8 核，**SMT 關閉**，Thread(s) per core = 1） |
| 異質核心 | **CPU 0、2、4、6 = Zen 5（max 5.09 GHz, CPPC highest_perf ≈ 196–208）**；**CPU 1、3、5、7 = Zen 5c（max 3.51 GHz, CPPC 135）** |
| ISA | AVX2、AVX-512F、FMA |
| Cache | L1d 48 KiB/核、L1i 32 KiB/核、L2 1 MiB/核（共 8 MiB）、L3 16 MiB（共用 1 份） |
| NUMA | 1 個 NUMA node |
| 記憶體 | 30 GiB／節點（Slurm 可分配 30000 MB） |
| 網路 | 1 GbE（`enp100s0`, speed=1000），無 InfiniBand；Open MPI 走 `btl/tcp`（節點內 `btl/sm`） |
| OS | Ubuntu 24.04.2 LTS，kernel 7.0.0-31-generic（計算節點）／7.0.0-28-generic（登入節點） |
| perf | perf 7.0.12；計算節點 `perf_event_paranoid=-1`（可用 `perf stat`、`perf c2c`） |

Slurm partitions：

| Partition | 節點 | 限制 | 備註 |
|---|---|---|---|
| `mixed`（預設） | nova-c[01-07] | 2 h | 非獨占 |
| `big` / `little` | nova-c[01-07] | 最多 2 節點、2 h | `Exclusive=NODE` —— 單機效能實驗用這兩個，避免別人的 job 干擾 |

> **對實驗設計的影響**：每個節點有 4 個大核 + 4 個小核，時脈差約 1.45×。
> K-means 每個點的工作量相同，但「平均切給 8 個執行緒」時，跑在小核上的執行緒會比較慢 → 實際上**有負載不平衡**。
> 這點必須在 E4／E5 中記錄執行緒綁核方式（`taskset`／`OMP_PROC_BIND`），並作為 load balancing 分析的材料。

## 2. 編譯器與函式庫

| 工具 | 版本 | 取得方式 |
|---|---|---|
| gcc | 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1) | 系統 |
| Open MPI | 5.0.10 | `module load mpi/openmpi/5.0.10` |
| Intel MPI | latest | `module load mpi/intel/latest`（備用，未使用） |
| AOCC | 5.2.0 | `module load compiler/aocc/5.2.0`（未使用） |
| Nsight Systems / Compute | 2026.1.3 / 2026.2.1 | `module load profiler/...`；叢集**沒有 NVIDIA GPU**，只能用來開啟 GPU 機器產生的報告 |
| nvcc | 12.6.85（**只用於編譯檢查**） | NVIDIA 官方 redist 壓縮檔（cuda_nvcc／cuda_cudart／cuda_cccl 12.6）解壓到 `/srv/nova/scratch/users/pp26s116/cuda-12.6` |
| Python | 3.12.3；numpy、matplotlib 裝在 `/srv/nova/scratch/users/pp26s116/venv` | |

## 3. 儲存空間

- 家目錄配額 **4 GB**（已用約 2.9 GB）→ 資料集、venv、CUDA 編譯器都放在 BeeGFS scratch：
  `/srv/nova/scratch/users/pp26s116/`（2.5 TB，計算節點也看得到）。
- 資料集目錄：`/srv/nova/scratch/users/pp26s116/kmeans_data`（Makefile 變數 `DATA_DIR` 可覆寫）。

## 4. GPU 平台（另一台機器）

nova 叢集**沒有 NVIDIA GPU**（計算節點只有 AMD Radeon 860M 內顯，無 `/dev/nvidia*`、無 CUDA）。
CUDA 實驗在另一台機器上以 `scripts/gpu_run.sh` 執行，結果帶回後記錄於此：

| 項目 | 內容 |
|---|---|
| GPU 型號 | （待補：`nvidia-smi`） |
| Driver / CUDA | （待補） |
| Host CPU | （待補） |
| PCIe 世代／實測頻寬 | （待補） |
| OS | （待補） |
