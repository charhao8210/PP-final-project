# Collatz 最長鏈的平行計算：Pthreads／MPI／CUDA

搜尋 1 ≤ n < N 中 Collatz 步數最多的起點（同步數取較小的 n），並輸出全部步數總和作為 checksum。
研究不規則負載、共享記憶化、SIMT 分歧三個平行化問題。設計細節見 `docs/design_decisions.md`。

## 狀態

| 部分 | 程式 | 正確性測試 |
|---|---|---|
| 循序 S0–S3 | `serial/collatz_serial.c` | 通過 |
| Pthreads T1–T4 | `pthread/collatz_pthread.c` | 通過 |
| MPI M1–M4 | `mpi/collatz_mpi.c` | 通過（含跨節點） |
| CUDA C1–C4 | `cuda/collatz_cuda.cu` | 通過（gpu4，RTX 5090；nova 上只能檢查編譯） |
| CPU 實驗 E1–E5、E8 | `scripts/exp_E*.sh`、`scripts/run_all.sh` | 完成，全部量測都與標準答案一致 |
| GPU 實驗 E6、E7 | `scripts/exp_E6.sh`、`exp_E7.sh`、`gpu_run.sh` | 完成（gpu4，步驟見 `docs/GPU_INSTRUCTIONS.md`） |
| 報告 | `docs/report.md`（hw2 格式） | 除組員資料與參考文獻確認外已完成 |
| 工作紀錄 | `docs/WORKLOG.md` | — |
| 分工 | `docs/TEAM.md` | A：Pthreads + E2–E4；B：MPI + E5、E8；C：CUDA + E1、E6、E7 |

## 編譯與測試（nova）

```bash
make                 # serial、pthread、mpi、tools → bin/（MPI 預設用 /opt/nova/openmpi/5.0.10-ucx，跨節點需要 UCX 版）
make cuda-check CUDA_ARCH=sm_80   # nova 上只檢查 CUDA 能否編譯
make test            # 正確性測試（約 1 分鐘）；FULL=1 make test 另外跑 N=1e8
```

效能量測請在計算節點上做，並且**自己綁核**：`sbatch` 的批次腳本看得到整台 8 核，partition 不會限制
（CPU 0、2、4、6 是大核，1、3、5、7 是小核）。

## 重現實驗（nova）

```bash
nohup scripts/run_all.sh > results/logs/run_all.log 2>&1 &   # 全部 CPU 實驗，33 個 job，約 2 小時
scripts/run_all.sh E2 E4                                      # 只跑部分實驗
/srv/nova/scratch/users/pp26s116/venv/bin/python tools/plot_results.py   # 畫圖 + results/summary.md
```

- 每個 job 在 10 分鐘內（QOS 上限），結果寫到 `results/raw/<實驗>_<part>.csv`；單獨跑一個 part：
  `sbatch -p mixed -N1 -n1 -c8 -t 10 scripts/exp_E3.sh memo_shared`（用法寫在每個腳本的開頭）。
- 每組設定 1 次 warm-up + 5 次量測，報告中位數；每次量測都和標準答案比對。
- `results/old_build/`：因量測問題作廢的舊資料（見 `docs/WORKLOG.md` §3），畫圖程式不會讀。

## GPU 機器

```bash
scripts/gpu_run.sh build    # 編譯；之後 test、e6_B<block>、e7_<組>、ncu 各用一個 srun（gpu4 每個 job 5 分鐘，見 docs/GPU_INSTRUCTIONS.md）
```
預設 `CUDA_ARCH=sm_120`（RTX 5090）；其他 GPU 加 `CUDA_ARCH=sm_XX`。CUDA_HOME 會從 `nvcc` 的位置自動判斷。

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
