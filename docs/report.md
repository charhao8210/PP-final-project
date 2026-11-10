---
title: 平程期末專題 report
tags: [PP2026, Final Project]
---

# CS542200 Parallel Programming — Final Project: 不規則負載與共享記憶化下的 Collatz 最長鏈平行計算

*Parallel Collatz Longest-Chain Search under Irregular Workloads and Shared Memoization: A Study with Pthreads, MPI, and CUDA*

[TOC]

## 1. Identification

| 項目 | 內容 |
|---|---|
| 題目 | 不規則負載與共享記憶化下的 Collatz 最長鏈平行計算：Pthreads、MPI 與 CUDA 之比較 |
| 成員 | 甘宸豪（115062206）、TODO、TODO |
| 平台 | CPU：課程 nova cluster；GPU：課程 GPU server（gpu4） |
| 程式碼 | `serial/`、`pthread/`、`mpi/`、`cuda/`；實驗 `scripts/exp_E*.sh`；畫圖 `tools/plot_results.py` |

## 2. Introduction

### 2.1 研究動機

**一個定義只有一行、卻需要超級電腦的問題。**
Collatz 函數的規則很簡單：n 是偶數就除以 2，是奇數就變成 3n+1。Collatz 猜想說，從任何正整數出發反覆套用這個規則，最後都會到達 1。
這個猜想至今沒有被證明，數學界只能靠大規模計算驗證。Barina 把驗證範圍推進到 2⁶⁸ [2]，後來又推進到 2⁷¹ [1]，
過程中從最初的 CPU 演算法到最佳的 GPU 演算法共加速了 1,335 倍，並動用了多台超級電腦上的數千個平行 worker；
更早的 yoyo@home 志願計算計畫也驗證到 87 × 2⁶⁰ [3]。Collatz 計算是一個真實存在、而且高度依賴平行計算的應用。

**一個很小的計算核心，就同時包含三個典型的平行化難題。**
每個起點之間沒有資料相依，看起來是「天生可平行」的問題，但實際平行化時會遇到三個在許多應用中都會出現的困難：

1. **不規則負載**：每個起點要走的步數差異極大，而且無法事先預測。steps(26) = 10、steps(27) = 111、steps(28) = 18；
   n < 10⁶ 的範圍內最大 524 步、平均 131.4 步。把範圍平均切給各個執行緒，不保證工作量平均。
   我們使用的 nova 每台有 4 個大核和 4 個小核（5.09 GHz 與 3.51 GHz），更讓「平均切」的假設失效。
2. **共享狀態**：記憶化（memoization）把算過的答案記起來，可以大幅減少計算量，但也把純計算的問題變成大量的隨機記憶體存取，
   並引入共享狀態：多個執行緒要共用同一張表嗎？要加鎖嗎？各自建表會讓命中率下降多少？
   工作分配的方式還會改變「哪些值先被算出來」，進而影響命中率。
3. **SIMT 分歧**：GPU 的一個 warp 有 32 個 thread 同步執行，必須等步數最多的那個算完。
   以我們的模型計算（§6.4.6），最直接的 GPU 寫法只有約六成的 lane 在做有用的工作。

**三種平行技術各自對應不同的問題**：Pthreads 研究共享記憶體下的工作分配與同步；MPI 研究分散式記憶體下的分配、通訊與記憶化；
CUDA 研究 SIMT 分歧。三者解同一個問題、要得到同一組答案，比較才公平。

**答案可以精確驗證**：全部是整數運算，每個版本的三個輸出必須和標準答案完全一致，沒有浮點誤差的空間，
所以所有效能比較都建立在「結果確定正確」的基礎上。

**本專題的定位**：不追求打破驗證紀錄，而是在小規模（N ≤ 10⁹）上，把各個設計決策的影響拆開來量化。

![fig01_steps](../results/plots/fig01_steps.png)

**Figure 1.** 左：n < 10⁵ 的步數分布；右：n ≤ 200 時相鄰起點的步數。步數極不規則，而且整體隨 n 緩慢變大。

### 2.2 研究問題

| RQ | 問題 | 實驗 |
|---|---|---|
| RQ1 | 不規則負載下，block、cyclic、dynamic 分配與 chunk 大小的影響？ | E2 |
| RQ2 | 四種記憶化設計的命中率、加速比？記憶化會不會讓程式變成 memory bound？ | E3 |
| RQ3 | 工作分配方式如何影響共享記憶化表的命中率？ | E4 |
| RQ4 | MPI 靜態分配 vs master-worker；分散式記憶體下記憶化表該各自建立還是廣播？ | E5 |
| RQ5 | warp divergence 損失多少？persistent threads 能改善多少？記憶化在 GPU 上是否有效？ | E6、E7 |
| RQ6 | 演算法優化與平行化各自貢獻多少加速？ | E1、E8 |

## 3. Problem Definition

- **步數 steps(n)**：從 n 開始反覆套用 Collatz 函數直到變成 1 的次數；steps(1) = 0、steps(27) = 111。
- **搜尋範圍**：1 ≤ n < N。
- **輸出**：`best_n`（步數最多的起點，**同步數取較小的 n**）、`best_steps`、`sum_steps`（全部步數的總和，當作 checksum）。
- **正確性**：每次執行都和 `tests/expected.csv` 比對三個輸出，必須完全一致。標準答案的來源：
  小 N 用獨立的 Python 實作計算；10⁶–10⁹ 與規格提供的值一致；實驗另外用到的 N 由我們的 S2 和 S3（兩條不同的計算路徑）各算一次，結果一致才採用。
  `make test` 共 1,506 組（各版本 × 分配方式 × 執行緒數／rank 數 × 邊界情況），全部通過。

## 4. Implementation Overview

```mermaid
graph LR
    A[工作分配<br/>block / cyclic / dynamic<br/>master-worker] --> B[計算核心<br/>steps of n<br/>記憶化 + 演算法優化]
    B --> C[歸約<br/>argmax + tie-break<br/>sum of steps]
```

所有版本共用同一個計算核心（`common/collatz_common.h`）：步數的算法、查表規則、argmax 的比較規則（步數大者優先、同步數取小 n）都只寫在這裡一次，
不同平行技術只負責「怎麼分工作」和「怎麼合併結果」。

| 版本 | 技術 | 內容 |
|---|---|---|
| S0–S3 | 循序 | S0 直接模擬；S1 + 記憶化；S2 + 合併步、ctz；S3 + k 步查表 |
| T1–T4 | Pthreads | T1 不記憶化；T2 每個執行緒一張私有表；T3 共用一張表；T4 兩階段（先平行建表、再唯讀） |
| M1–M4 | MPI | M1 block；M2 cyclic；M3 master-worker；M4 MPI + Pthreads hybrid |
| C1–C4 | CUDA | C1 grid-stride；C2 persistent threads；C3 + 唯讀記憶化表；C4 + 合併步、ctz |

## 5. Optimization Techniques

### 5.1 記憶化（S1）

#### 目的
很多起點的軌跡會經過「已經算過的數字」。例如算 27 時會經過 82、41、124…，如果更早就算過 41 的步數，走到 41 就可以直接停。

#### 做法與原因
- 用一個 `uint16_t memo[M]` 記錄 steps(n)，0 代表「還不知道」（steps(n) = 0 只有 n = 1，而迴圈走到 1 就結束，不會查到 `memo[1]`）。
- 循序版從小到大處理起點，所以途中只要遇到 n < s（比目前起點小的數），它一定已經算過，直接加上 `memo[n]` 就結束。
- 每個起點的步數 < 65,536，用 2 bytes 存就夠，M = 10⁸ 時表是 200 MB。

#### 虛擬碼
```
for s = 1 to N-1:
    n = s; steps = 0
    while n != 1:
        if n < s and n < M: steps += memo[n]; break
        n = (n is even) ? n / 2 : 3n + 1
        steps += 1
    if s < M: memo[s] = steps
```

### 5.2 合併步與 ctz（S2）

#### 目的
減少迴圈的次數與分支。

#### 做法與原因
- **合併步**：奇數 n 做完 3n+1 一定是偶數，下一步一定是除以 2，所以直接算 (3n+1)/2，一次走 2 步。
- **ctz**：偶數 n 的尾端有幾個 0，就要連續除幾次 2。用 `__builtin_ctzll`（一個 CPU 指令）數出 0 的個數 z，一次右移 z 位、算 z 步。
- 兩者都只改變「迴圈怎麼跳」，步數照樣還原成標準步數，所以答案與 S0 完全相同。

#### 虛擬碼
```
while n != 1:
    if n is odd:  n = (3n + 1) / 2;  steps += 2
    else:         z = ctz(n); n = n >> z;  steps += z
```

### 5.3 k 步查表（S3）

#### 目的
一次處理 k 步，再減少迴圈次數。

#### 做法與原因
把 n 寫成 2ᵏ·a + b（b 是 n 的最低 k 個 bit）。接下來 k 步「每一步是奇數還是偶數」只由 b 決定，所以 k 步之後的值是 3ᶜ·a + d，
其中 c（這 k 步中奇數步的次數）和 d 只跟 b 有關，可以事先算好放在 2ᵏ 項的表裡 [7]。
這只在 n ≥ 2ᵏ 時使用：每一步最多讓 n 減半，k 步之內不可能到 1，所以不會「跳過」1。

一個附帶的好處：k 步查表直接算 3ᶜ·a + d，不會產生中間的最大值。起點 12,327,829,503 的軌跡最高到 2.07×10¹⁹，超過 64-bit 上限，
逐步模擬會溢位，S3 卻能精確算出 543 步（以 Python 大整數驗證）。

#### 虛擬碼
```
precompute for every b < 2^k: c[b], d[b] such that T^k(2^k a + b) = 3^c[b] a + d[b]
while n != 1:
    if n >= 2^k:
        a = n >> k; b = n & (2^k - 1)
        n = 3^c[b] * a + d[b];  steps += k + c[b]
    else: one normal step
```

### 5.4 動態分配（load balancing）

#### 目的
讓每個執行緒差不多同時做完。

#### 做法與原因
- **block** 把範圍切成 T 段連續區間。問題有兩個：步數隨 n 慢慢變大，後段的執行緒工作比較多；而且跑在小核上的執行緒本來就比較慢。
- **cyclic** 把範圍切成很多小塊、輪流分，可以平均掉「後段比較多」的問題，但每個執行緒分到的量仍然一樣，**沒辦法照顧到大小核的速度差**。
- **dynamic** 用一個共享的計數器，誰做完就用 atomic fetch-and-add 拿下一塊。做得快的執行緒自然多拿，所以同時解決兩個問題。
  計數器用 relaxed 記憶體順序就夠了：它只需要保證每一塊「恰好被一個執行緒拿到」，不用來傳遞其他資料。
- chunk 太小時，每一塊都要做一次 atomic，所有執行緒搶同一條 cache line；太大時，最後一塊會讓某個執行緒單獨做很久。

#### 虛擬碼
```
shared counter next = 0
each thread:
    loop:
        k = atomic_fetch_add(next, 1)
        if k * chunk >= N: break
        process [k * chunk, (k + 1) * chunk)
```

### 5.5 共享記憶化表與良性 race（T3、T4）

#### 目的
多個執行緒共用一張表，讓別人算過的結果也能用。

#### 做法與原因
多個執行緒同時讀寫同一張表卻不加鎖，答案為什麼還是對的？

1. 任何執行緒寫入 `memo[s]` 的值都是 steps(s)，這是 s 的固定函數，與誰算、何時算無關。所以一格裡只可能是 0 或正確的值。
2. 讀到非 0 → 一定是正確的步數，直接用；讀到 0 → 當作不知道，繼續往下算，答案照樣正確，只是少了一次命中。
3. 所以這個 race 只影響「命中率」（效能），不影響答案，稱為**良性 race**。
4. 讀寫仍然用 relaxed atomic：保證每次讀寫都是不可分割的 16-bit 存取（不會讀到寫了一半的值），也讓程式符合 C11 記憶體模型。
   在 x86 上 relaxed 的 load／store 就是一般的 `mov`，沒有額外成本。

平行版和循序版的查表規則不同：表不是從小到大依序填滿的，n < s 不保證已經算過；反過來，比 s 大的數也可能已經被別的執行緒算好。
所以平行版改成「只要 n < M 就查，非 0 才用」。

**T4 兩階段**：先用所有執行緒平行算 [1, M)（同時填表），`pthread_barrier_wait` 等所有人做完，表就完整了；之後處理 [M, N) 時表是唯讀的，不再寫入。

#### 虛擬碼
```
T3 (each thread, dynamic chunks):
    while n != 1:
        if n < M:
            v = atomic_load_relaxed(memo[n])
            if v != 0: steps += v; break
        one step
    if s < M: atomic_store_relaxed(memo[s], steps)

T4: phase 1 = T3 on [1, M); barrier; phase 2 = read-only lookups on [M, N)
```

### 5.6 MPI：master-worker 與自訂歸約

#### 目的
在分散式記憶體上分工作、合併結果。

#### 做法與原因
- **M1 block／M2 cyclic** 事先分好，計算過程中完全不用通訊。
- **M3 master-worker**：rank 0 管理「下一塊」，worker 做完一塊就傳訊息要下一塊，**這個請求訊息順便帶回上一塊的結果**，所以不需要額外的訊息。
  master 也可以在兩次服務之間自己算一塊（用 `MPI_Iprobe` 檢查有沒有人在等）。
- **自訂歸約**：(best_n, best_steps) 用 `MPI_Type_create_struct` 定義成一個 MPI 型別，再用 `MPI_Op_create` 定義「步數大者優先、同步數取小 n」的運算，
  一次 `MPI_Reduce` 就得到答案；這個運算可交換、可結合，所以宣告為 commutative。sum_steps 用一般的 `MPI_SUM`。
- **分散式記憶化**：(a) 不記憶化；(b) 每個 rank 自己建完整的表（重複計算、零通訊）；(c) rank 0 建表後 `MPI_Bcast`（M = 10⁸ 時 200 MB）。
- **M4 hybrid**：每個 rank 內用 Pthreads，rank 內的執行緒共用一張表（`MPI_THREAD_FUNNELED`，只有主執行緒呼叫 MPI）。

#### 虛擬碼
```
master:                                  worker:
    while workers active:                    result = empty
        recv request (with result) from w    loop:
        merge result                             send request(result) to master
        send next chunk or STOP to w             recv chunk
                                                 if STOP: break
                                                 result = process(chunk)
all: MPI_Reduce(best, custom op); MPI_Reduce(sum, MPI_SUM)
```

### 5.7 GPU：persistent threads 與單層迴圈（C2）

#### 目的
減少 warp 內 thread 互相等待的時間。

#### 做法與原因
- **C1 grid-stride**：一個 warp 的 32 個 thread 處理 32 個連續起點。每個 thread 跑完自己的內層 while 迴圈才能換下一個起點，
  但 warp 要等 32 個裡步數最多的那個跑完，其他 thread 這段時間只是陪著空轉。
- **C2 persistent**：grid 剛好填滿 GPU，每個 thread 用 `atomicAdd` 從全域計數器拿下一批起點。
  關鍵在**迴圈寫成單層**：每一圈不是「走一步」，就是「這個起點做完了，記錄結果、換下一個起點」。
  這樣一個 thread 的起點做完時不用等別人，下一圈就開始算新的起點。如果寫成兩層迴圈（外層換起點、內層走步數），
  先做完的 thread 會停在內層迴圈出口等整個 warp，persistent 就沒有效果。
- **歸約**：把 (steps, n) 編成一個 64-bit 的 key = (steps << 40) | (2⁴⁰ − 1 − n)。步數大的 key 大；同步數時 n 越小 key 越大。
  warp 內用 `__shfl_down_sync` 取最大值後，每個 warp 只做一次 `atomicMax`，就同時完成 argmax 和 tie-break。sum 也是 warp 內先加總再 `atomicAdd`。

#### 虛擬碼
```
C2 (each thread):
    s = lo + atomicAdd(counter, batch); e = s + batch; n = s; steps = 0
    while s < hi:
        if n == 1 or memo hit:
            record (s, steps)
            s += 1
            if s == e: s = lo + atomicAdd(counter, batch); e = s + batch
            n = s; steps = 0
        else:
            one step
    warp reduce (sum, max key); lane 0: atomicAdd(sum), atomicMax(key)
```

### 5.8 程式碼層面：讓編譯器把設定放在暫存器

#### 目的
讓所有版本的計算核心產生同樣好的機器碼，比較才公平。

#### 做法與原因
第一版的計算核心在迴圈裡直接更新查表統計（`st->lookups++`）。編譯器無法確定這個指標不會指到設定結構（記憶化表位置、M、是否開合併步…），
所以每走一步都要重新從記憶體讀一次設定。更嚴重的是，同一個函式在不同地方被 inline 之後產生的機器碼不一樣：
在同一顆核心上用同一個演算法，單執行緒時 block、cyclic、dynamic、循序版的時間竟然是 1.95、2.10、2.20、2.47 秒，差了 27%。
改成「先把設定讀進區域變數、統計先記在區域變數、最後才寫回」之後，四者變成 1.86、1.94、1.88、1.95 秒（差距 4% 以內）。
這個問題是在第一輪實驗中發現的，發現後我們重跑了全部實驗，報告中的數據都是修正後的版本。

## 6. Experiment & Analysis

### 6.1 系統環境

- **CPU**：nova cluster，每台 AMD Ryzen AI 7 350，4 個大核 Zen 5（CPU 0／2／4／6，最高 5.09 GHz）+ 4 個小核 Zen 5c（CPU 1／3／5／7，3.51 GHz），
  無 SMT，L3 16 MB，30 GB RAM；節點之間 1 Gbps 乙太網路。實驗期間 nova-c02 停用，可用 6 台。
- **軟體**：gcc 13.3（`-O3 -march=native`）、Open MPI 5.0.10（UCX 版，`srun --mpi=pmix` 啟動）、Slurm。
- **Slurm 限制**：每個 job 最多 10 分鐘、每人同時最多 16 顆 CPU（2 台）。所以 MPI 最多 16 個 rank，每組實驗切成多個 10 分鐘內的 job。
- **GPU**：課程 GPU server gpu4（NVIDIA RTX 5090），細節見 §6.4.6。

### 6.2 效能指標與量測方式

- **時間**：程式內用 `clock_gettime(CLOCK_MONOTONIC)`（MPI 用 `MPI_Wtime`、GPU 用 `cudaEvent`）。
  - `compute`：處理數字的時間；Pthreads 是整個團隊從開始到全部結束，MPI 是最慢 rank 的計算時間，GPU 是 kernel 時間。
  - `setup`：配置與預先觸碰記憶化表、建表（MPI／CUDA）；`comm`：MPI 的廣播、master-worker 訊息與歸約。
  - `total`：setup + compute + comm。
- **imbalance** = 各執行緒（或 rank）計算時間的最大值 ÷ 平均值；1.0 代表完全平衡。
- **重複次數**：每組 1 次 warm-up（不記錄）+ 5 次量測，報告中位數，誤差線是標準差。
- **加速比** S(p) = T(1) / T(p)；效率 E(p) = S(p) / p。
- **綁核**：執行緒（`CZ_PIN`）和 MPI rank（`srun --cpu-bind`）都依序綁到「4 個大核 → 4 個小核」，所以 1–4 個執行緒只用大核，5–8 個開始加入小核。
- **正確性**：每一次量測都和標準答案比對，答案不對的那一筆不採用（實際上全部正確）。
- **Profiler**：`perf stat` 量 instructions、cycles、cache-misses、L1D load misses。

### 6.3 實驗設定

| 實驗 | 內容 | N | 平台 |
|---|---|---|---|
| E1 | S0–S3 與各項演算法優化的拆解；記憶化表大小 M；k 步查表的 k | 10⁸（M 掃描用 10⁹） | 1 個大核 |
| E2 | T1 × block／cyclic／dynamic × chunk；執行緒 1–8；只用大核 vs 只用小核 | 10⁸ | 1 台 |
| E3 | T1–T4 × 執行緒 1、2、4、6、8；perf stat | 5×10⁸，M = 10⁸ | 1 台 |
| E4 | T3 × 分配方式 × chunk 對命中率的影響 | 5×10⁸，M = 10⁸ | 1 台 |
| E5 | MPI strong／weak scaling、master-worker chunk、分散式記憶化、hybrid | 2×10⁸–10⁹ | 1–2 台 |
| E6 | GPU：C1 vs C2 × batch × block；理論與實測 warp 效率 | 10⁹ | gpu4 |
| E7 | GPU：記憶化表大小、`__ldg`、合併步與 ctz | 10⁹ | gpu4 |

M = 10⁸ 的表是 200 MB，遠大於 16 MB 的 L3，用來觀察記憶化帶來的記憶體存取成本。

### 6.4 實驗數據分析

（實驗進行中，結果完成後填入。）

## 7. Challenges

1. **良性 race 的正確性**：共享表沒有加鎖，必須論證為什麼答案仍然正確（§5.5），並用 1,506 組測試驗證。
2. **tie-break 的一致性**：「同步數取小 n」要在每一層歸約都成立：執行緒合併、`MPI_Op`、GPU 的 64-bit key。測試特別構造了 N = 56（54 和 55 都是 112 步）並讓兩者落在不同的執行緒／rank。
3. **64-bit 溢位**：規格原本認為 n < 10¹⁰ 的軌跡遠小於 2⁶⁴，實際上起點 8,528,817,511 的軌跡最高到 2⁶⁴ 的 98.4%，12,327,829,503 已經溢位，所以每次 3n+1 前都要檢查。
4. **編譯器產生的機器碼不一致**：同一個演算法在不同呼叫點差 27%（§5.8），第一輪實驗因此作廢重跑。
5. **大小核**：同樣的工作量，小核要多花約 45% 的時間，靜態分配的假設失效。
6. **叢集限制**：每個 job 10 分鐘、每人 16 顆 CPU；跨節點的 MPI 要用 UCX 版 Open MPI 才能正確選網卡。
7. **沒有本機 GPU**：CUDA 程式在 nova 上只能檢查編譯，實際執行要到 gpu4。

## 8. Related Work

- **Barina** 的收斂驗證：2⁶⁸ [2]、2⁷¹ [1]，從最初的 CPU 演算法到最佳的 GPU 演算法共加速 1,335 倍，使用多台超級電腦上的數千個 worker。
- **yoyo@home** 志願計算計畫驗證到 87 × 2⁶⁰ [3]；**Roosendaal** 整理步數紀錄與軌跡最大值紀錄 [4]；**OEIS A006877** 列出步數紀錄的起點 [5]。
- **k 步查表**的理論基礎是 Terras 對 Collatz 函數奇偶序列的分析 [7]；Lagarias 的綜述 [6]。
- 本專題的差異：不追求更大的驗證範圍，而是在小規模上系統性比較分配策略、記憶化設計、MPI 通訊方式與 GPU 執行模型的取捨。

## 9. Contributions of Each Member

| 成員 | 貢獻 |
|---|---|
| 甘宸豪 | TODO |
| TODO | TODO |
| TODO | TODO |

## 10. Conclusion and Future Work

（實驗完成後填入。）

未來工作：128-bit 路徑（支援更大的起點）、GPU 上的 k 步查表、多 GPU、改做 Barina 的「收斂驗證」任務（只要軌跡掉到起點以下就停，並用 mod 2ᵏ 篩掉大部分起點）。

## References

> 標「TODO 確認」的項目還沒對照原文，繳交前要確認卷期、頁碼、DOI。

1. David Barina. 2025. Improved verification limit for the convergence of the Collatz conjecture. *The Journal of Supercomputing*.（TODO 確認：標題、卷期、DOI）
2. David Barina. 2021. Convergence verification of the Collatz problem. *The Journal of Supercomputing* 77, 2681–2688.（TODO 確認）
3. yoyo@home. Collatz Conjecture project. https://www.rechenkraft.net/yoyo/（TODO 確認）
4. Eric Roosendaal. On the 3x+1 problem. http://www.ericr.nl/wondrous/
5. OEIS Foundation Inc. Sequence A006877. https://oeis.org/A006877
6. Jeffrey C. Lagarias. 1985. The 3x+1 Problem and Its Generalizations. *The American Mathematical Monthly* 92, 1, 3–23.
7. Riho Terras. 1976. A stopping time problem on the positive integers. *Acta Arithmetica* 30, 241–252.

## Appendix A: AI Interaction Summary

本專題使用 Claude Code（Claude Opus 5.5）協助。人與 AI 的分工：

| 階段 | AI 做的事 | 我們做的事 |
|---|---|---|
| 題目 | 依規格檢查可行性；發現規格對 64-bit 溢位的假設錯誤 | 決定題目與研究問題 |
| 程式 | 撰寫各版本、測試與實驗腳本；發現並修正編譯器產生不一致機器碼的問題 | 審查程式碼、要求簡化成能自己解釋的寫法 |
| 實驗 | 依叢集限制設計實驗、送 Slurm job、畫圖 | TODO |
| 報告 | 撰寫初稿與分析 | TODO：修改、確認每個結論 |

詳細紀錄見 `docs/WORKLOG.md`。
