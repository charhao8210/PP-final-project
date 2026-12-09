# B：MPI 教學

負責：`mpi/collatz_mpi.c`；實驗 E5、E8；報告 §2、§5.6、§6.4.5、§6.4.8、§6.5、§8、§10；整合報告與簡報。

先讀 `00_basics.md`。hybrid（M4）裡面用的是 A 的執行緒團隊（T3、T4），E8 用到 C 的 k 步查表，
所以 `A_pthreads.md` 的 §2–§4 和 `C_cuda.md` 的 §2.4 也要看。

## 一頁摘要

1. **16 個 rank 時，master-worker 最快**（1.69 秒，block 1.91 秒）：worker 做完才要下一塊，大核自動多做。rank 少時反而吃虧，因為 master 不計算。
2. **讓 master 也幫忙算，反而慢 2 倍**：master 在算的時候沒辦法回應，做完的 worker 都在等它。
3. **多台機器時，表要在開始算之前建好**：跨機器時各自建表（local）比傳過去（bcast）快，因為 200 MB 走 1 Gbps 網路至少 1.6 秒。
4. **hybrid 2 rank × 8 執行緒 + local 表是最好的 CPU 做法**（2.84 秒）；再加 k 步查表是 **0.745 秒**，比單核 S2 快 32.8 倍。（E8）

---

## 1. 基本觀念

| 名詞 | 意思 |
|---|---|
| process／rank | MPI 的每個工作者是一個獨立的 process，**各自有自己的記憶體**，編號叫 rank（0 … P−1） |
| `MPI_Send`／`MPI_Recv` | 點對點傳訊息，`Recv` 會等到訊息來才往下 |
| `MPI_Iprobe` | 「看一下」有沒有訊息在等，不會卡住 |
| tag | 訊息的標籤，用來分辨訊息種類（這裡 `TAG_REQ` = 要工作、`TAG_WORK` = 發工作） |
| `MPI_Reduce` | 把每個 rank 的值用某個運算（加總、最大值…）合併到一個 rank |
| `MPI_Bcast` | 一個 rank 把資料傳給所有 rank |
| `MPI_Gather` | 把每個 rank 的資料收集到一個 rank |
| master-worker | 一個 rank 專門發工作，其他 rank 做完就來要下一塊 |
| hybrid | 每個 rank 裡面再開多個執行緒（MPI + Pthreads） |
| strong scaling | 總工作量固定，增加 rank 數，看時間降多少 |
| weak scaling | 每個 rank 的工作量固定，rank 越多 N 越大，理想上時間不變 |

---

## 2. 程式碼導讀：`mpi/collatz_mpi.c`

### 2.1 版本對照

| 參數 | 版本 | 做法 |
|---|---|---|
| `-s block` | M1 | rank r 負責連續的 [1 + (N−1)·r/P, 1 + (N−1)·(r+1)/P)（`:199`） |
| `-s cyclic -c K` | M2 | 每 K 個一塊，第 g 塊給 rank g mod P（`:203`） |
| `-s dynamic -c K` | M3 | master-worker（`:208`）；加 `--master-works` 時 master 也算 |
| `-T t`（只配合 block） | M4 | hybrid：每個 rank 開 t 個執行緒，rank 內用 dynamic 分 |

| `--variant` | 記憶化 |
|---|---|
| `none` | 不記憶化 |
| `local` | 每個 rank 自己建完整的 [1, M) 表（重複計算，不用傳） |
| `bcast` | rank 0 建表，再用 `MPI_Bcast` 傳給大家 |
| `shared` | 每個 rank 一張表，邊算邊填 |

### 2.2 自訂資料型別與合併方式（`:36–56`、`:171–173`）

答案是 (best_n, best_steps) 一對值，要用「步數多的贏；一樣多時 n 小的贏」來合併，MPI 內建的 `MPI_MAX` 做不到，所以自己定義：

```c
typedef struct { uint64_t n; uint32_t steps; } cz_best;          // :36

static void best_op(void *in, void *inout, int *len, MPI_Datatype *dt) {   // :38
    for i < *len: if (cz_better(a[i], b[i])) b[i] = a[i];        // 用同一個 cz_better
}

MPI_Type_create_struct(2, {1,1}, {offsetof(n), offsetof(steps)}, {MPI_UINT64_T, MPI_UINT32_T}, &tmp);  // :51
MPI_Type_create_resized(tmp, 0, sizeof(cz_best), &t);             // :52 把結構尾端的 padding 也算進去
MPI_Op_create(best_op, 1 /* 可交換 */, &best);                    // :173
MPI_Reduce(&b, &gb, 1, best_t, best, 0, MPI_COMM_WORLD);          // :217
```

- **為什麼要 `resized`**：`cz_best` 是 8 + 4 = 12 bytes，但編譯器會補到 16 bytes（對齊）。不 resize 的話，MPI 以為一個元素是 12 bytes，傳陣列時會錯位。
- **為什麼可以標成「可交換」**：「取比較好的那個」不管順序怎麼合併結果都一樣（可交換、可結合），MPI 可以用任何順序合併。
- sum_steps、查表次數用一般的 `MPI_Reduce(MPI_SUM)`（`:218`）。

### 2.3 M3：master-worker（`:82–146`）

**worker**（`:128`）：

```c
for (;;) {
    pack(&part, msg);                       // 上一塊的結果（第一次是空的）
    MPI_Send(msg, 6, ..., 0, TAG_REQ);      // 「我要下一塊」，順便交上一塊的結果
    MPI_Recv(&g, 1, ..., 0, TAG_WORK);      // 收到第 g 塊，或 STOP
    if (g == STOP) break;
    do_chunk(g, &part);                     // 算 [1 + g·chunk, 1 + (g+1)·chunk)
}
```

**master**（`:101`）：

```c
while (還有 worker 沒收到 STOP || (master 要算 && 還有塊)) {
    if (master 要算) MPI_Iprobe(...) 看有沒有人在等;       // :109
    if (有人在等) {
        MPI_Recv(請求)  → 合併結果                           // :111
        回覆下一塊編號，發完了就回 STOP                       // :115–117
    } else {
        自己算一塊                                          // :122
    }
}
```

- **請求訊息順便帶回上一塊的結果**（6 個數：best_n、best_steps、sum、count、lookups、hits，`pack` `:86`），不用另外傳結果。
- 只有 1 個 rank 時，master 自己算全部（`:104` 的 `works = ... || P == 1`）。
- 最後所有 rank 還是一起做 `MPI_Reduce`：worker 的答案已經交給 master，自己的累加器是空的，所以不會重複算（`:214` 的註解）。

### 2.4 記憶化表的準備（`:178–192`）

```c
if (local || (bcast && rank == 0)) run_threads(..., 1, M, count = 0);   // :184 建表，不算進答案
if (bcast) 分段 MPI_Bcast，每段最多 1 GB                                 // :187
```

- 建表用 `run_threads`（`:59`），也就是 A 的執行緒團隊；`count = 0` 表示只填表。
- **為什麼要分段**：MPI 的 count 參數是 `int`，最多約 2×10⁹，表大於 2 GB 時一次傳不完。
- 計時：建表算在 `setup_s`，廣播算在 `comm_s`（`:192`、`:249`）。

### 2.5 M4：hybrid（`:59–79`、`:151`、`:199–202`）

- `MPI_Init_thread(..., MPI_THREAD_FUNNELED, ...)`（`:151`）：可以有多個執行緒，但**只有主執行緒呼叫 MPI**。
- block 時每個 rank 呼叫 `run_threads` 處理自己那一段：T 個執行緒、rank 內 **dynamic**、chunk 4096、共用 rank 的表。
- 所以：`shared` + 執行緒 = rank 內的 T3；`local`／`bcast` + 執行緒 = 表先建好再只讀 = rank 內的 T4。
- 只配合 block，是為了讓程式保持簡單（`design_decisions.md` §8）。

### 2.6 計時與輸出（`:212–268`）

- `compute_s` = 所有 rank 計算時間的**最大值**；`comm_s` = 通訊時間的最大值，**包含等別人的時間**（例如最後 `MPI_Reduce` 要等最慢的 rank），所以 imbalance 越大，comm 也越大。
- master 不計算時，imbalance 不算 rank 0（`:231`）。
- 每個 rank 的時間和工作量用 `MPI_Gather` 收到 rank 0（`:225`），`-D` 會寫成明細。

---

## 3. 怎麼跑（叢集設定，報告 §7 第 6 點）

- **跨機器要用 UCX 版的 Open MPI**（`/opt/nova/openmpi/5.0.10-ucx`），一般版會選錯網路卡。環境變數在 `scripts/mpi_env.sh`。
- 用 `srun --mpi=pmix` 啟動，不用 `mpirun`。
- 綁核（`scripts/exp_E5.sh` 的 `one_node`／`two_node`）：
  - 一台：`--cpu-bind=map_cpu:0,2,4,6,1,3,5,7`，rank 依序綁「4 大核 → 4 小核」。
  - 兩台 4 rank × 4 執行緒：`mask_cpu:0x0f,0xf0`，每個 rank 拿 4 顆 CPU（2 大 2 小），兩個 rank 一樣快。
  - 兩台 2 rank × 8 執行緒：`mask_cpu:0xff`，每個 rank 整台。
- Slurm 限制：每人最多 16 顆 CPU，所以 MPI 最多 16 rank（2 台）。

demo：

```bash
make
source scripts/mpi_env.sh
salloc -p mixed -N2 --ntasks-per-node=8 --exclusive -t 10     # 拿兩台
srun -N2 -n16 --mpi=pmix --cpu-bind=map_cpu:0,2,4,6,1,3,5,7 bin/collatz_mpi -N 2e8 -s block
srun -N2 -n16 --mpi=pmix --cpu-bind=map_cpu:0,2,4,6,1,3,5,7 bin/collatz_mpi -N 2e8 -s dynamic -c 100000
srun -N2 -n2 --ntasks-per-node=1 -c8 --mpi=pmix --cpu-bind=mask_cpu:0xff bin/collatz_mpi -N 1e9 -M 1e8 -s block --variant local -T 8
```

---

## 4. E5：MPI（報告 §6.4.5，`scripts/exp_E5.sh`）

設定：1–8 個 rank 在同一台（依序綁大核 → 小核），16 個 rank 用兩台。M3 的 master 只發工作（只有 1 個 rank 時自己算）。

### 4.1 strong scaling（part `strong_*`，N = 2×10⁸，不記憶化）

| 版本 | P = 1 | 2 | 4 | 8 | 16 | 16 個 rank 的加速比 |
|---|---|---|---|---|---|---|
| M1 block | 20.06 | 10.39 | 5.27 | 3.95 | 1.91 | 10.5 |
| M2 cyclic（chunk 4096） | 20.52 | 10.46 | 5.35 | 3.98 | 1.96 | 10.5 |
| M3 master-worker（chunk 10⁵） | 20.59 | 21.83 | 7.38 | 3.91 | **1.69** | **12.2** |

1. **16 個 rank 時 M3 最快**：雖然只有 15 個 worker，還是比 block 快 11%。block 的 imbalance 是 1.20（小核拿到一樣多卻要多花約 39% 的時間）；
   M3 大核上的 worker 各算約 1,580 萬個數字、小核上約 1,100 萬個，imbalance 1.007。
2. **rank 少時 M3 吃虧**：2 個 rank 只有 1 個 worker，比 1 個 rank 還慢；4 個 rank 只有 3 個 worker。
   少一個 rank 的代價越來越小（16 個時只少 1/16），load balancing 的好處越來越大。
3. **cyclic 平均了工作量，但平均不了速度**：只用大核時（2、4 個 rank）cyclic 的 imbalance 1.00、block 1.02；用到小核後兩者都是 1.20。
4. **8 → 16 幾乎剛好快 2 倍**（3.95 → 1.91）：每個 rank 只在最後傳一次結果，資料量和 N 無關，跨兩台幾乎沒有成本。

### 4.2 weak scaling（part `weak_*`，每個 rank 5×10⁷ 個數字）

| 版本 | P = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| M1 block | 4.84 | 5.09 | 5.31 | 8.10 | 8.12 |
| M3 master-worker | 4.96 | 10.69 | 7.43 | 8.01 | **7.14** |

5. **4 → 8 變慢是因為小核，不是傳訊息**：剛好是開始用到小核的時候；8 → 16 幾乎不變，表示跨機器沒有額外成本。
   1 → 4 也增加 10%，因為 N 變大後每個數字的平均步數也變多。

### 4.3 master-worker 的 chunk 與 master 要不要算（part `mw_*`，16 rank，N = 10⁹）

| chunk | 10³ | 10⁴ | 10⁵ | 10⁶ | 10⁷ |
|---|---|---|---|---|---|
| master 只發工作 (s) | 11.20 | 9.38 | **9.08** | 9.13 | 9.83 |
| master 也幫忙算 (s) | 21.03 | 19.59 | 19.24 | 18.64 | 22.49 |

7. **chunk 太小，master 忙不過來**：10³ 時有 10⁶ 次請求，master 一次只能處理一個，worker 要排隊。
   **chunk 太大，最後幾塊讓人等**：10⁷ 時只有 100 塊分給 15 個 worker，最後一輪有人沒事做（imbalance 1.09）。
8. **master 也幫忙算，慢 2 倍（最常被問！）**：master 在算自己那一塊時（`:122`）沒辦法回應請求，做完的 worker 都在 `MPI_Recv` 等它；
   等它算完，一次回覆 15 個請求，worker 又差不多同時做完、同時等。每一輪變成「worker 算一塊 + master 算一塊」，所以慢約 2 倍。
   改進方法是讓 master 每次只算很小一段就檢查一次；我們選最簡單的：master 只發工作。這是我們自己的設計錯誤，報告裡保留了這個比較。

### 4.4 多台機器的記憶化（part `memo_P8`、`memo_P16`，M1 block，N = 10⁹，M = 10⁸）

| 記憶化 | 8 rank（1 台）總時間 | 建表 | 16 rank（2 台）總時間 | 建表 |
|---|---|---|---|---|
| 不記憶化 | 20.98 | – | 10.23 | – |
| local | 9.27 | 2.64 | **6.02** | 2.64 |
| bcast | **8.78** | 2.38 | 7.63 | 2.30 |
| 邊算邊填（shared） | 31.41 | – | 16.67 | – |

9. **要先把 [1, M) 的表建好，記憶化才有用**：local、bcast 都比不記憶化快 1.3–2.4 倍。
10. **local 還是 bcast，看網路快不快**：同一台時 200 MB 在機器內部傳，bcast 稍快；兩台時 200 MB 要走 1 Gbps 網路（至少 1.6 秒），各自重算比較快。
    local = 用多餘的 CPU 換掉傳資料。
11. **邊算邊填在 block 下完全沒用，還變慢**：16 個 rank 中只有 rank 0、1 的數字小於 M，其他 rank 的表永遠是空的，
    卻每一步都去查一張 200 MB 的空表（每次都 cache miss），比不記憶化慢 1.5–1.6 倍。和 A 的 E4（block 讓共用表失效）是同一個問題。

### 4.5 hybrid（part `hybrid`，16 顆 CPU、2 台，N = 10⁹，M = 10⁸）

| | 16 rank × 1 執行緒 | 4 × 4 | 2 × 8 |
|---|---|---|---|
| 不記憶化 | 10.33 | 8.37 | 8.45 |
| 邊算邊填（rank 內 T3） | 16.65 | 13.48 | 13.16 |
| local（rank 內一起建表後只讀，T4） | 6.06 | 3.31 | **2.84** |

12. **hybrid 一次解決兩個問題**：
    - rank 內用 dynamic 分給執行緒，大小核的速度差在 rank 裡就被吸收（不記憶化：10.33 → 8.37）。
    - 同一個 rank 的執行緒共用一張表，建表由 8 個執行緒一起做（2.64 → 0.35 秒），記憶體從 16 張表變 2 張。
    - **2 × 8 + local 是 N = 10⁹ 時最快的 CPU 做法（2.84 秒）**，比單核 S2（24.18 秒）快 8.5 倍。

---

## 5. E8：最好的組合（報告 §6.4.8，`scripts/exp_E8.sh`）

設定：N = 10⁹、M = 10⁸。1 台用 T3 + dynamic（chunk 65536）；2 台用 hybrid 2 × 8 + local。k 步查表見 C 的教學 §2.4。

| 組合 | 核心數 | 時間 (s) | 比 S2 快幾倍 |
|---|---|---|---|
| S2（記憶化 + 合併步 + ctz） | 1 | 24.42 | 1.0 |
| S3（+ k 步查表，k = 16） | 1 | 6.56 | 3.7 |
| T3 共用表（合併步 + ctz） | 8 | 4.28 | 5.7 |
| T3 共用表（合併步） | 8 | 4.17 | 5.9 |
| T3 共用表 + k 步查表（k = 16） | 8 | 1.13 | 21.6 |
| M1 16 rank，不記憶化 | 16 | 10.23 | 2.4 |
| M1 16 rank，local 表 | 16 | 6.02 | 4.1 |
| hybrid 2 × 8，local 表 | 16 | 2.80 | 8.7 |
| hybrid 2 × 8，local + k 步查表（k = 12） | 16 | 0.849 | 28.8 |
| **hybrid 2 × 8，local + k 步查表（k = 16）** | 16 | **0.745** | **32.8** |
| GPU C2 + 合併步、ctz，不記憶化 | RTX 5090 | 0.121 | 203 |
| GPU C2 + 合併步、ctz + 記憶化 M = 10⁶（含建表） | RTX 5090 | **0.059** | **414** |

1. **演算法和平行化的效果可以相乘**：k 步查表在單核快 3.7 倍，在 8 執行緒（4.28 → 1.13）和 16 核（2.80 → 0.745）也都快約 3.8 倍。
   因為 k 步查表只改「每個數字怎麼算」，不改「數字怎麼分」。
2. **平行化要搭配對的記憶化做法**：同樣 16 核，M1 不記憶化 10.23 秒、hybrid + local 2.80 秒，差 3.7 倍。
3. **CPU 最好 0.745 秒**，比單核 S2 快 32.8 倍、比單核 S3 快 8.8 倍。16 核的理想值約 8 + 8 × 0.72 = 13.8 倍，達到 64%。
   損失主要來自兩個 rank 之間用 block 分（imbalance 1.15：rank 1 的數字比較大、步數比較多）和建表時間（0.14 秒）。
4. **GPU 比最好的 CPU 快 12.6 倍**（0.059 vs 0.745），而且 GPU 版還沒有 k 步查表。

---

## 6. 你負責的寫作

- **§2 前言**：研究動機（三個難題）、研究問題 RQ1–RQ6、名詞說明。
- **§8 相關研究**：Barina 驗證到 2⁶⁸、2⁷¹（GPU 版比最初的 CPU 版快 1,335 倍）；yoyo@home 驗證到 87 × 2⁶⁰；
  本專題的不同在於固定 N ≤ 10⁹、一次只改一個因素，把每個設計選擇的影響分開量出來。
- **§6.5 綜合討論**：每個 RQ 一句結論 + 三個跨實驗的觀察（工作量一樣 ≠ 時間一樣；分法會影響記憶化；量之前要先確認機器的行為）。
- **§10 結論**：六點主要結論 + 限制 + 未來工作。前言提出的問題，結論要一一回答。

---

## 7. 可能被問的問題

**Q：master 只發工作，不是浪費一個 rank 嗎？**
A：rank 少時是（2 個 rank 時比 1 個還慢）。但 16 個 rank 時只少 1/16，換到的是大小核自動平衡，整體比 block 快 11%。

**Q：master 也幫忙算為什麼會慢 2 倍？**
A：master 算一塊的時候沒辦法回應，做完的 worker 都在等。每一輪變成 worker 算一塊 + master 算一塊。

**Q：master 會不會變成瓶頸？**
A：chunk 太小時會：chunk 10³ 時有 10⁶ 次請求，比 chunk 10⁵ 慢 23%。chunk 10⁵ 時請求很少，master 不是瓶頸。

**Q：為什麼要自訂 MPI_Op，不能用 MPI_MAXLOC？**
A：`MPI_MAXLOC` 步數一樣時也會取比較小的位置，但它的「位置」是 `int`（32-bit），我們的 n 是 64-bit（程式支援超過 2³¹ 的 N）。
自訂型別和運算可以直接重用 `cz_better`，和執行緒、GPU 用同一條規則，不用另外確認兩邊一致。

**Q：MPI_Type_create_resized 是做什麼的？**
A：結構有 padding（12 bytes 補到 16 bytes），resize 讓 MPI 知道一個元素實際佔 16 bytes，傳陣列時才不會錯位。

**Q：local 和 bcast 哪個好？**
A：看網路。同一台機器 bcast 稍快；跨機器時 200 MB 走 1 Gbps 至少 1.6 秒，自己重算 2.64 秒但不用等網路，整體 local 快。用 hybrid 時建表由 8 個執行緒一起做只要 0.35 秒，local 更划算。

**Q：為什麼邊算邊填的表在 MPI 下沒用？**
A：用 block 時大部分 rank 的數字都 > M，它們的表永遠是空的，查表只會 cache miss。每個 rank 各自一張表，也看不到別人填的。

**Q：hybrid 為什麼比純 MPI 好？**
A：rank 內用 dynamic 吸收大小核的差異；同一台的執行緒共用一張表（記憶體少、建表快 7.5 倍）。

**Q：跨兩台機器有通訊成本嗎？**
A：計算過程中不用傳資料，只有最後合併一次（M3 的請求也很小）。8 → 16 rank 幾乎剛好快 2 倍，weak scaling 8 → 16 時間不變。唯一大的是 bcast 200 MB 的表。

**Q：為什麼用 srun 不用 mpirun？為什麼要 UCX 版？**
A：跨機器時一般版 Open MPI 的 TCP 會選錯網路卡，連不上；UCX 版搭配 `srun --mpi=pmix` 可以正常跨機器（hw2 也是這樣）。

**Q：E8 為什麼 hybrid 還只有理想值的 64%？**
A：兩個 rank 之間用 block 分，rank 1 的數字比較大、步數比較多（imbalance 1.15），加上建表 0.14 秒。可以改成 rank 之間也用 master-worker，但現在的 hybrid 只配合 block。
