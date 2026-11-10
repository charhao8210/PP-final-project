# Collatz 最長鏈的平行計算：Pthreads／MPI／CUDA

搜尋 1 ≤ n < N 中 Collatz 步數最多的起點（同步數取較小的 n），並輸出全部步數總和作為 checksum。
研究不規則負載、共享記憶化、SIMT 分歧三個平行化問題。設計細節見 `docs/design_decisions.md`。

## 狀態

| 部分 | 程式 | 正確性測試 |
|---|---|---|
| 循序 S0–S3 | `serial/collatz_serial.c` | 通過（nova-head） |
| Pthreads T1–T4 | `pthread/collatz_pthread.c` | 通過（nova-head） |
| MPI M1–M4 | `mpi/collatz_mpi.c` | 通過（nova-head，單機多 process） |
| CUDA C1–C4 | `cuda/collatz_cuda.cu` | 只做過編譯檢查（nova 沒有 GPU）；**待在 GPU 機器上執行** |
| 實驗腳本 E1–E8、畫圖 | — | 尚未撰寫 |
| 報告框架 | `docs/report_draft.md`（Markdown；最後再轉成 ACM sigconf） | — |

## 編譯與測試（nova）

```bash
module load mpi/openmpi/5.0.10
make                 # serial、pthread、mpi、tools → bin/
make cuda-check CUDA_ARCH=sm_80   # nova 上只檢查 CUDA 能否編譯
make test            # 正確性測試（約 1 分鐘）；FULL=1 make test 另外跑 N=1e8
```

效能量測請在計算節點上做：`srun -p big -N1 -n1 -c8 ...`（`big`／`little` 是獨占節點）。

## GPU 機器

```bash
scripts/gpu_run.sh          # 環境資訊 + 編譯 + CUDA 正確性測試 → results/gpu_<host>_<時間>.tar.gz
```
nvcc < 11.6 時加 `CUDA_ARCH=sm_XX`；CUDA 不在 `/usr/local/cuda` 時加 `CUDA_HOME=...`。

## 命令列

| 參數 | 意義 |
|---|---|
| `-N <n>` | 搜尋 1 ≤ n < N（可寫 `1e9`、`10^9`） |
| `-M <m>` | 記憶化表涵蓋 n < M（0 = 不記憶化；實際大小截到 N） |
| `-T <t>` | 執行緒數 |
| `-s block\|cyclic\|dynamic` | 分配方式（MPI 的 `dynamic` = master-worker） |
| `-c <chunk>` | cyclic／dynamic 的 chunk；CUDA persistent 的 batch |
| `-B`、`-G`、`-S` | CUDA block 大小、grid 大小（0 = 自動）、每次 launch 的數字個數 |
| `--variant` | serial：`s0\|s1\|s2\|s3`；pthread：`none\|private\|shared\|twophase`；mpi：`none\|local\|bcast\|shared`；cuda：`naive\|persistent` |
| `--opt` | `merge,ctz,ktable=K,ldg` 或 `none`（覆蓋版本預設） |
| `--master-works` | MPI master-worker：master 也計算 |
| `-D <file>` | 附加寫入每個執行緒／rank 的明細 CSV |
| `-q` | 只印 CSV |
| `--single <n>` | 只算 steps(n)（溢位單元測試） |
| 環境變數 `CZ_PIN` | 例如 `0,2,4,6,1,3,5,7`：執行緒依序綁到這些 CPU |

版本對照：T1 = `pthread --variant none`、T2 = `private`、T3 = `shared`、T4 = `twophase`；
M1 = `mpi -s block`、M2 = `-s cyclic`、M3 = `-s dynamic`、M4 = 加上 `-T > 1`；
C1 = `cuda --variant naive`、C2 = `persistent`、C3 = 加 `-M`、C4 = 加 `--opt merge,ctz`。

每次執行最後一行（`CSV,` 開頭）：

```
impl,variant,N,M,threads,ranks,block,grid,sched,chunk,total_s,compute_s,comm_s,setup_s,best_n,best_steps,sum_steps,memo_lookups,memo_hits,imbalance,correct
```
`correct` 是與 `tests/expected.csv` 比對的結果（OK／WRONG／N/A）。

## 工具

- `tools/verify.py`：檢查 CSV 輸出與 `tests/expected.csv` 是否完全一致
- `tools/gen_expected.py`：獨立的 Python 實作，產生小 N 的標準答案
- `bin/steps_dump` + `tools/warp_efficiency.py`：C1 的理論 SIMT 效率
