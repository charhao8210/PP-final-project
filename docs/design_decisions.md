# 設計決策紀錄

每一項：選項 → 取捨 → 決定。報告的 Proposed Solution／Challenges 章節可直接引用。

## 1. 共享記憶化表的正確性論證（T3、T4 階段一、MPI shared／hybrid）

**設定**：`uint16_t memo[M]`，`memo[n] = 0` 代表未知，否則 `memo[n] = steps(n)`。多個執行緒同時讀寫，不加鎖。

1. **寫入的值是確定的**：任何執行緒寫 `memo[s]` 時寫的都是 `steps(s)`，這是 s 的純函數，與誰算、何時算無關。
   所以同一格只可能出現兩種值：0 或 `steps(s)`。兩個執行緒同時寫同一格，寫的是同一個值。
2. **讀到的值永遠可用**：讀到非 0 → 一定是正確的 `steps(n)`，直接加上即可；讀到 0 → 視為未知，繼續往下模擬，
   結果仍然正確，只是少了一次命中。**race 只影響效能（命中率），不影響結果**——這就是「良性 race」。
3. **為什麼要用 atomic**：在 C11 記憶體模型下，兩個執行緒對同一個非 atomic 物件「一寫一讀」且沒有同步就是 data race
   （undefined behavior），編譯器理論上可以做出破壞上面論證的轉換（例如把一次讀拆成兩次）。
   用 `__atomic_load_n`／`__atomic_store_n` 可以保證每次讀寫都是不可分割的 16-bit 存取（不會讀到寫了一半的值），也讓程式沒有 UB。
4. **為什麼 relaxed 就夠**：表中每一格是獨立、自足的資訊，不用來「發布」任何其他資料，正確性也不依賴不同格之間的先後順序。
   relaxed 仍保證單一位置的不可分割性與修改順序一致，這正是上面需要的全部性質。
   x86 上 relaxed 的 16-bit load／store 就是一般的 `mov`，沒有額外成本（acquire／release 在 x86 上也幾乎免費，但語意上不需要）。
5. **為什麼 0 可以當「未知」**：`steps(n) = 0` 只在 n = 1 成立；迴圈條件是 `while (n != 1)`，所以永遠不會查 `memo[1]`；
   對 s ≥ 2 寫入的值 ≥ 1。不會有「值是 0 但其實已知」的歧義。
6. **uint16 夠用嗎**：N = 10⁹ 時最大步數為 986（tests/expected.csv），10¹⁰ 以內也遠小於 65,535；`cz_memo_store` 仍會檢查，超過就報錯結束。
7. **T4 的 barrier**：階段一結束時 `pthread_barrier_wait` 提供同步（happens-before），階段二讀到的表一定是完整的；
   階段二只處理 s ≥ M，不會再寫表，所以是真正的唯讀。

## 2. 查表規則

| 規則 | 用在 | 理由 |
|---|---|---|
| 只在 n < s 時查（`below_only=1`） | S1–S3、MPI／CUDA 的循序建表 | 循序遞增處理時，n < s 的值保證已知，不需要查到 0 的無效查表 |
| 只要 n < M 就查，非 0 才用 | T2、T3、T4、MPI、CUDA | 平行時表不是依序填滿的，n < s 不保證已知；反過來 n > s 也可能已被別的執行緒算好 |

`memo_lookups`／`memo_hits` 因此在不同版本中意義略有不同（循序版查表必中），比較命中率時要說明。

## 3. 記憶化表大小截到 N

只有起點 s < N 會被寫入表，所以 M > N 時 `[N, M)` 永遠是 0、只浪費記憶體。所有版本一律 `M_eff = min(M, N)`，
CSV 的 M 欄位記錄的是 `M_eff`。

## 4. 演算法優化與步數

- 合併步：奇數 n → `(3n+1)/2`，算 2 步（奇數的 3n+1 必為偶數）。
- ctz：偶數 n → `n >> ctz(n)`，算 ctz(n) 步。若結果為 1，總步數正好等於去掉的 2 的個數，與逐步相同。
- k 步查表（S3）：只在 n ≥ 2^k 時使用——每個 T 步最多讓 n 減半，k 步內不可能到 1，所以不會「跳過 1」。
  標準步數 = k + c(b)。k 可設 1–20，預設 12；最佳 k 由 E1 量測。

## 5. 64-bit 溢位

- **規格 §3.3 的假設不成立**：n = 8,528,817,511（< 10¹⁰）的軌跡最大值為 18,144,594,937,356,598,024 = 0.984 × 2⁶⁴（Python 大整數驗證）。
  n = 12,327,829,503 的最大值 2.07×10¹⁹ 已超過 2⁶⁴。N 接近 10¹⁰ 時溢位檢查是必要的。
- 逐步模擬（S0–S2、所有平行版、CUDA）：做 3n+1 前檢查 `n > (2^64 − 2)/3`，會溢位就印出起點並以 exit code 3 結束（CUDA 由 device 設旗標、host 檢查）。
- k 步查表：用 `__builtin_mul_overflow`／`__builtin_add_overflow` 檢查 `3^c·a + d`。這個公式**不會產生中間的峰值**，
  所以 S3 可以精確算出 steps(12,327,829,503) = 543，而逐步模擬會報溢位。兩種行為都是正確的（測試都有涵蓋）。
- 量測檢查成本：`bin/collatz_serial_nocheck` 以 `-DCOLLATZ_NO_OVERFLOW_CHECK` 編譯，只用於 E1 對照，正式結果一律用有檢查的版本。
- 128-bit 路徑：未實作（可選；列為 future work）。

## 6. 計時欄位的定義

| 欄位 | serial／pthread | MPI | CUDA |
|---|---|---|---|
| `setup_s` | 配置並預先觸碰記憶化表 | rank 0 的配置 + 建表（local／bcast） | CPU 建表 + cudaMalloc + 表的 H2D（不含 context 建立） |
| `compute_s` | 處理 [1, N) 的牆鐘時間（T4 含兩個階段） | 各 rank 計算時間的**最大值** | 所有 kernel 的 cudaEvent 時間總和 |
| `comm_s` | -1 | 各 rank 通訊時間（廣播 + master-worker 訊息 + 歸約）的**最大值** | -1 |
| `total_s` | setup + compute | 從 barrier 後到歸約完成（rank 0） | setup + kernel + 結果 D2H |
| `imbalance` | 各執行緒計算時間 max/avg | 各 rank 計算時間 max/avg（master 不計算時排除 rank 0） | -1 |

- **預先觸碰表**：`calloc` 的頁面在第一次寫入時才 page fault；為了讓 compute 時間不混入 page fault，表在 setup 時用 `memset` 觸碰。
  T2 的 T 張私有表也是在 setup 循序觸碰。
- 各執行緒的計算時間只算處理數字的時間，不含等 barrier。

## 7. 工作分配細節（Pthreads）

- `block`：把 [lo, hi) 直接切成 T 段連續區間（`[lo + len·t/T, lo + len·(t+1)/T)`），不使用 chunk。
- `cyclic`／`dynamic`：chunk 由 `-c` 指定（預設 4096）。
- dynamic 的計數器是「區塊編號」，用 `__atomic_fetch_add(..., __ATOMIC_RELAXED)`：只需要「每個區塊恰好被拿一次」，
  這由 fetch_add 的原子性保證，不需要 acquire／release。計數器獨佔一條 cache line。
- 每個執行緒的結果結構 `cz_tres` 以 `aligned(64)` 配置，避免 false sharing；join 後由主執行緒依 `cz_better` 合併。
- **大小核**：nova 的每個節點有 4 個 Zen 5（5.09 GHz）+ 4 個 Zen 5c（3.51 GHz）。block 分配即使工作量相同也會不平衡。
  `CZ_PIN="0,2,4,6,1,3,5,7"` 可把執行緒依序綁核；E2 要記錄綁核方式，這是 load balancing 分析的重點材料。

## 8. MPI

- **分配**：M1 block 依數字個數切；M2 cyclic 以 chunk 輪流；M3 master-worker。
- **M3 協定**：worker 送出請求（訊息內容 = 上一塊的部分結果：best_n、best_steps、sum、count、lookups、hits）→ master 合併後回覆下一個區塊編號，
  發完後回覆 STOP。`--master-works` 時 master 用 `MPI_Iprobe` 檢查有無請求，沒有就自己算一塊。
  P = 1 時 master 一定自己算。M3 只支援 `-T 1`（FUNNELED 下讓執行緒參與 master-worker 需要另外的同步設計，不在範圍內）。
- **最後的歸約**對所有分配方式都一樣：worker 的答案已經交給 master，自己的累加器是空的（單位元），所以歸約結果不會重複計算。
- **自訂歸約**：`cz_best {uint64 n; uint32 steps}` 用 `MPI_Type_create_struct` + `MPI_Type_create_resized`（包含結構尾端 padding），
  `MPI_Op_create(cz_best_op, commute=1)`。argmax 加上 tie-break 是可交換、可結合的，所以 commute = 1 是正確的。
- **分散式記憶化**：`none`；`local` 每個 rank 用自己的執行緒建完整的 [1, M) 表（重複計算、零通訊）；
  `bcast` rank 0 建表後分段 `MPI_Bcast`（每段 ≤ 1 GB，因為 count 是 int）；`shared` 邊算邊填（rank 內共用）。
- **Hybrid（M4）**：`MPI_Init_thread(MPI_THREAD_FUNNELED)`，只有主執行緒呼叫 MPI。只配合 block（每個 rank 一段連續範圍），rank 內執行緒一律用 dynamic 分配；cyclic／master-worker 都是單執行緒。這是為了讓程式保持簡單：每條路徑都是一段直白的迴圈。
  `local`／`bcast` + 執行緒 = rank 內 T4（先平行建表，之後唯讀）；`shared` + 執行緒 = rank 內 T3。
- 錯誤處理：`MPI_ERRORS_RETURN` + `MPI_CHECK`，失敗時 `MPI_Abort`。

## 9. CUDA

- **C2 為什麼要攤平迴圈**：若寫成「for 每個起點 { while (n != 1) 一步 }」的巢狀迴圈，先算完的 lane 會停在內層迴圈出口等整個 warp
  （編譯器在迴圈出口放 reconvergence 點），persistent 就沒有意義。攤平成單層迴圈後，每次迭代每個 lane 都在做「一步」或
  「記錄結果並換下一個起點」，lane 不會閒置，只有整個 kernel 最後的尾巴會有分歧。
- **grid**：`-G 0` 時兩種 kernel 都用 SM 數 × `cudaOccupancyMaxActiveBlocksPerMultiprocessor`，比較才公平。
- **歸約 key**：`(steps << 40) | ((2^40 − 1) − n)`：步數大的 key 大；同步數時 n 小的 key 大 → 一次 `atomicMax` 同時完成 argmax 與 tie-break。
  需要 N ≤ 2^40（程式會檢查）。
- **記憶化**：表在 CPU 循序建好（S2 規則）再複製到 GPU，kernel 只讀。`--opt ldg` 用 `__ldg`，否則用一般 const 指標，比較兩者。
  GPU 端不統計 lookups／hits（每次查表都做 atomic 計數會嚴重干擾效能），CSV 填 -1。
- **溢位**：device 偵測到時用 `atomicCAS` 記錄第一個起點，host 檢查後 exit 3。
- **分段 launch**（`-S`）：顯示用的 GPU 有 watchdog，單一 kernel 太久會被中止；必要時分段，時間為各段 kernel 時間總和。
- k 步查表沒有移植到 GPU（表的隨機存取在 GPU 上的效益不確定，列為 future work）。

## 10. 標準答案的來源（tests/expected.csv）

- N ≤ 1,000,003：`tools/gen_expected.py`，與 C 程式不共用任何程式碼的 Python 實作（大整數、直接依定義）。
  其中 N = 10⁶ 與規格 §3.2 一致。tie-break 案例：N = 56 時 54 與 55 都是 112 步，答案必須是 54。
- N = 10⁷、10⁸、10⁹：取自規格 §3.2。10⁷ 已由本專案的 S0–S3 重現；10⁸、10⁹ 由 `FULL=1 make test` 與之後的實驗確認。

## 11. 計算核心的寫法會影響所有實驗的公平性

- **現象**（第一輪實驗時發現）：同一顆核心（CPU 0）、同一個演算法（T1、merge + ctz、N = 2×10⁷、單執行緒），
  只是呼叫的地方不同，時間就不一樣：pthread block 1.95 s、cyclic 2.10 s、dynamic 2.20 s、循序版 2.47 s（差 27%）。
- **原因**：`cz_steps` 在熱迴圈中透過指標更新統計（`st->lookups++`）。編譯器無法排除這個指標指到設定結構 `c` 的可能（aliasing），
  每一步都要重新從記憶體讀 `c->M`、`c->merge` 等設定；而且這個函式在四個呼叫點被 inline 之後，各自產生不同的機器碼。
- **修正**：設定先讀進 `const` 區域變數、統計先記在區域變數，迴圈結束才寫回；`cz_range` 也在區域變數上累加。
  修正後四者為 1.86、1.94、1.88、1.95 s（差距 4% 以內），答案不變（`make test` 1,506 組通過）。
- **處理**：第一輪已完成的實驗（E2 的部分資料）全部刪除，用修正後的程式碼重跑。
- **第二個現象**（第二輪實驗時發現）：單執行緒 cyclic 是雙峰的（10.1 s 或 12.6 s），block、dynamic 穩定。
  綁 CPU 0 各跑 30 次（N = 10⁷）：cyclic 7/30 次慢 1.23 倍，block、dynamic 0/30；`setarch -R` 關掉 ASLR 後 cyclic 仍 7/30 → 不是位址造成的。
- **修正**：`cz_range` 改成 `noinline`，所有呼叫點共用同一份熱迴圈機器碼 → 三者都是 0.93 s、0/30 慢。代價約 3%（block、dynamic 0.90 → 0.93 s）。
  確切硬體原因未確認。E1–E4 的舊資料移到 `results/old_build/`，全部用新版重跑；E5 本來就在改版之後才開始執行。

## 12. 叢集限制與 MPI 啟動方式

- QOS `pp_student`：每個 job 最多 10 分鐘、每人同時最多 16 顆 CPU、最多 2 個 job 在跑、最多 20 個排隊。
  → 每組實驗切成多個 10 分鐘內的 part；`scripts/run_all.sh` 控制送出速度；MPI 最多 16 rank（2 台）。
- partition：`big` 分配 4 個大核（CPU 0、2、4、6）、`little` 分配 4 個小核、`mixed -c8` = 整台 8 核。
  **注意**：這個限制只對 `srun` 啟動的 step 有效；`sbatch` 的批次腳本本身看得到整台 8 核（`Cpus_allowed_list: 0-7`）。
  第一版的 E2 big／little 比較因此量到的是「4 個沒綁核的執行緒在整台機器上跑」，兩者時間一樣，已作廢；
  現在所有實驗都自己綁核（E1 `taskset -c 0`、Pthreads `CZ_PIN`、MPI `srun --cpu-bind`）。
- 跨節點時，一般版 Open MPI 的 TCP 會選錯網卡（"accepted a TCP connection ... cannot find a corresponding process"）。
  改用 `/opt/nova/openmpi/5.0.10-ucx` 並用 `srun --mpi=pmix` 啟動，環境變數與 hw2 跨節點時相同（`scripts/mpi_env.sh`）。
- rank 綁核：單台用 `--cpu-bind=map_cpu:0,2,4,6,1,3,5,7`（先大核）；兩台 4×4 用 `mask_cpu:0x0f,0xf0`（每個 rank 2 大 2 小，兩個 rank 一樣快）。
- 每個 part 寫自己的 CSV（`results/raw/<實驗>_<part>.csv`）：計算節點透過網路檔案系統寫家目錄，多個 job 同時附加寫入同一個檔案可能交錯。

## 13. 實驗規模的選擇

依校準量測（`mixed -c8`）：S0 在 N = 10⁸ 要 26 s；S2 在 10⁹（M = 10⁸）要 31 s；T1 8 執行緒在 10⁹ 要 19 s。
在「每次執行數秒到數十秒」和「每個 job 10 分鐘、6 次執行」之間取捨：

| 實驗 | N | 理由 |
|---|---|---|
| E1 | 10⁸；M 掃描用 10⁹ | S0 在 10⁹ 要 4 分鐘以上，6 次就超過 job 限制 |
| E2 | 10⁸ | T1 單執行緒約 10 s，8 執行緒約 2 s |
| E3、E4 | 5×10⁸，M = 10⁸ | 記憶化要 N > M 才有意義；T1 單執行緒約 60 s，仍在限制內 |
| E5 | strong 2×10⁸、weak 每 rank 5×10⁷、其餘 10⁹ | 單 rank 不記憶化在 2×10⁸ 約 20 s |

實驗用到、但標準答案表沒有的 N（5×10⁷、2×10⁸、4×10⁸、5×10⁸、8×10⁸），由 S2 與 S3 各算一次，結果一致才加入 `tests/expected.csv`。
