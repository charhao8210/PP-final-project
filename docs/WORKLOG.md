# 工作紀錄（Claude Code 做了哪些事）

> 2026-11-10 至 11-11，全部在 nova 上進行。依時間順序；每一項都寫「做了什麼、為什麼、結果」。
> commit 紀錄可用 `git log --oneline` 對照。

## 0. 前置

| 事項 | 說明 |
|---|---|
| 環境偵測 | nova 沒有 NVIDIA GPU；每台 4 大核（5.09 GHz）+ 4 小核（3.51 GHz）；家目錄配額只有 4 GB → 大檔案放 `/srv/nova/scratch/users/pp26s116/`；在 scratch 裝了只用來檢查編譯的 nvcc 12.6 和 numpy／matplotlib 的 venv |
| 題目 | 先依你提供的 K-means 規格做了 Phase 0，之後你改成 Collatz，K-means 的程式已刪除（git 歷史 `fd123a7` 仍可找回） |
| 讀之前的對話 | 讀了 hw1、hw2、lab3 的對話紀錄：得知 gpu4 GPU server、你對程式碼和報告的要求（能 demo、簡單、只寫自己懂的、hw2 報告格式）、hw2 量到小核約為大核 0.71 倍速度、跨節點 MPI 要用 UCX 版 Open MPI |

## 1. 程式碼

| 檔案 | 內容 |
|---|---|
| `common/collatz_common.h` | 所有 CPU 版本共用的計算核心：步數（記憶化、合併步、ctz、k 步查表）、溢位檢查、argmax 規則、參數、CSV 輸出 |
| `common/cz_threads.h` | Pthreads 執行緒團隊：block／cyclic／dynamic、兩階段 barrier、綁核（`CZ_PIN`） |
| `serial/collatz_serial.c` | S0–S3 |
| `pthread/collatz_pthread.c` | T1–T4 |
| `mpi/collatz_mpi.c` | M1–M4：自訂 MPI 型別 + `MPI_Op`、master-worker（請求順便帶回結果）、三種分散式記憶化、hybrid |
| `cuda/collatz_cuda.cu` | C1–C4：grid-stride、persistent + 單層迴圈、唯讀記憶化表、warp 歸約 + 64-bit key `atomicMax` |
| `tools/` | `verify.py`（比對標準答案）、`gen_expected.py`（獨立的 Python 實作）、`steps_dump` + `warp_efficiency.py`（GPU 理論效率）、`plot_results.py`（畫圖） |

**簡化**：依你在 hw2 的要求（code 要能 demo），把第一版的「工作域／stride」抽象拿掉，執行緒的三種分配各寫成一個直白的迴圈；
MPI hybrid 只配合 block；CUDA 的 template 組合改成一般參數。功能不變，測試全部重跑通過。

## 2. 正確性

- `tests/expected.csv`：小 N 用獨立的 Python 實作算；10⁶–10⁹ 與規格一致；實驗另外用到的 5 個 N 由 S2 與 S3 各算一次、結果一致才加入（best_n 都是 OEIS A006877 的紀錄值）。
- `make test`：1,506 組（各版本 × 分配 × 執行緒數／rank 數 × 邊界情況：N = 2、3、56、1,000,003；執行緒比工作多；M = 0；M > N；跨執行緒與跨 rank 的 tie-break；溢位），全部通過。

## 3. 發現的問題與修正

| # | 發現 | 處理 |
|---|---|---|
| 1 | 規格說 n < 10¹⁰ 的軌跡「遠小於 2⁶⁴」不正確：8,528,817,511 的最大值是 2⁶⁴ 的 98.4%，12,327,829,503 會溢位 | 溢位檢查必要；寫進報告 Challenges |
| 2 | S3 的 k 步查表能精確算出 12,327,829,503（543 步），因為它不產生中間峰值 | 測試改成「S3 必須算出 543，S0／S2 必須報溢位」 |
| 3 | 同一個演算法在不同呼叫點的時間差 27%（編譯器 aliasing + inline 產生不同機器碼） | 計算核心改用區域變數，差距降到 4% 內；第一輪實驗作廢重跑（報告 §5.8、design_decisions §11） |
| 4 | 跨節點 MPI 用一般版 Open MPI 會選錯網卡 | 改用 UCX 版 + `srun --mpi=pmix`（與 hw2 相同） |
| 5 | Slurm：每個 job 10 分鐘、每人 16 顆 CPU、`big` partition 只有 4 個大核 | 實驗切成 33 個 part；`run_all.sh` 控制送出 |
| 6 | GPU 理論效率模型在 N ≤ M 時沒有意義（全部第一次就命中） | 模型改用 N = 10⁹ |
| 7 | 第二輪資料中單執行緒 cyclic 是雙峰的（10.1 s／12.6 s），block、dynamic 穩定；關掉 ASLR 仍會發生 | `cz_range` 改成 `noinline`，所有分配方式共用同一份熱迴圈 → 0/30 次慢；E1–E4 第三次重跑（舊資料在 `results/old_build/`） |
| 8 | E2 只用大核／只用小核的時間竟然一樣 | 發現 `sbatch` 批次腳本不受 partition 的 CPU 限制（看得到 0–7）；改成明確綁核重跑 → 小核是大核的 0.72 倍速 |
| 9 | M3 的 master 也計算時比不計算慢 2 倍 | master 算完一整塊才回應請求，worker 都在等；strong／weak scaling 改用專職的 master 重跑，兩者的比較另外保留 |
| 10 | E1：拿掉溢位檢查反而慢 68%、「ctz」比「合併步 + ctz」快 | 用 perf 量分支預測失敗，確認是分支預測造成的（新增 E1 `branch` part） |
| 11 | E1：有記憶化時加 ctz 反而變慢 | perf 顯示 cache miss 變 2 倍（查表位址不再是連續的，prefetcher 跟不上）（新增 E1 `memoperf` part） |
| 13 | gpu4 的 QOS：每個 job 最多 5 分鐘、每張 GPU 最多 2 顆 CPU（`-c 4`、`-t 10` 都被拒絕） | 編譯移到 job 外，E6、E7 切成 11 個小 job；`gpu_run.sh` 自動找 CUDA_HOME |
| 14 | E7 的設定名稱含逗號（`merge,ctz`），CSV 多出一欄 | 資料中的名稱改成 `merge+ctz`（量測值不變），腳本同步修正 |
| 12 | 一度有兩個 Claude Code 程式同時接著這段對話在跑，互相覆蓋了 `scripts/exp_E8.sh` | 從對話紀錄找回原版、合併兩邊的內容；不完整的 E8 資料移到 `results/old_build/` 後重跑 |

## 4. 實驗

- CPU（E1–E5、E8）：33 個 Slurm job，`scripts/run_all.sh` 一鍵重跑（約 2 小時）；原始資料 `results/raw/`，圖 `results/plots/`，表格 `results/summary.md`。
  每一筆量測都和標準答案比對，全部正確。作廢的舊資料保留在 `results/old_build/`（不會被畫圖程式讀到）。
- GPU（E6、E7）：在 gpu4（RTX 5090）上執行，步驟見 `docs/GPU_INSTRUCTIONS.md`；68 組正確性測試、265 次量測全部正確。E6 的理論 warp 效率在 nova 上算。

**結果摘要**（詳細分析在報告 §6.4–§6.5）：

| 實驗 | 主要結果 |
|---|---|
| E1 循序 | 記憶化 15 倍、k 步查表（k = 16）共 27.8 倍；沒有記憶化時效能由分支預測決定（「ctz」比「合併步 + ctz」快 1.55 倍） |
| E2 load balancing | 小核 = 0.72 倍速；8 執行緒 dynamic 加速比 6.43（大小核理想值的 94%），block／cyclic 只有 5.4；加第 5 個執行緒（第一個小核）時 block 反而變慢 |
| E3 記憶化設計 | 共享表 T3 8 執行緒 1.85 秒，比不記憶化快 4.4 倍、比私有表快 3.1 倍；兩階段 T4 與 T3 相同 |
| E4 分配 × 共享表 | block 讓共享表失效一半（每個起點查表 2.19 次 vs 1.38 次），比 dynamic 慢 1.6–1.7 倍 |
| E5 MPI | 16 rank：專職 master 的 master-worker 最快（1.69 秒，block 1.91）；跨節點時 local 表比廣播快；hybrid 2 × 8 + local 最佳 |
| E6 GPU 分歧 | 模型：64% 的 lane 在工作；ncu 實測 45%（模型沒有計入同一次迭代裡的分支分歧）。persistent threads（batch ≥ 4）快 1.29 倍；batch = 1 時原子計數器成為瓶頸 |
| E7 GPU 記憶化 | 記憶化讓 kernel 快 3.8 倍，和模型預測只差 3–7%；`__ldg` 沒有差別；M = 10⁸ 時在 CPU 建表（2 秒）主導總時間，M = 10⁶ 總時間最短（0.059 秒） |
| E8 最佳組合 | CPU：2 台 16 核、hybrid + local 表 + k 步查表，N = 10⁹ 只要 0.745 秒（比單核 S2 快 32.8 倍）；GPU：0.059 秒（快 414 倍） |

## 5. 文件

| 檔案 | 內容 |
|---|---|
| `docs/report.md` | 期末報告（hw2 格式），含每個優化的原理與實驗分析 |
| `docs/design_decisions.md` | 每個設計選擇的理由（共享記憶化的正確性論證、計時定義、叢集限制…） |
| `docs/environment.md` | 平台資訊 |
| `docs/GPU_INSTRUCTIONS.md` | 在 gpu4 跑 CUDA 實驗的步驟 |
| `README.md` | 編譯、測試、重現實驗的方法 |
| `docs/TEAM.md` | 三人分工：每人負責的程式、實驗、報告段落與待辦 |

## 6. 需要你做／確認的事

1. ~~GPU 實驗~~：已完成（2026-11-11）。
2. **報告的 TODO**：§1、§9 的組員姓名（分工已寫入 `docs/TEAM.md` 與 §9）；Appendix A「我們做的事」；References 標「TODO 確認」的卷期、DOI。
3. **確認每個結論你都能解釋**：特別是 E1 的分支預測（§6.4.1 第 2、3 點）、E1 的 prefetcher（第 6 點）、E4 的 block 問題、E5 master 也計算為什麼慢 2 倍。有不懂的地方可以問我。
4. E1 第 3 點（拿掉溢位檢查反而慢）的「原因」是推測，報告裡已經寫明沒有直接驗證；如果不想放推測，可以只保留量測結果。
