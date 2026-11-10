# 不規則負載與共享記憶化下的 Collatz 最長鏈平行計算：Pthreads、MPI 與 CUDA 之比較

*Parallel Collatz Longest-Chain Search under Irregular Workloads and Shared Memoization: A Study with Pthreads, MPI, and CUDA*

> 期末報告框架（最後要轉成 ACM SIGCONF，4–8 頁，9pt）。
> 「**TODO**」標出每節該寫什麼、對應哪個 RQ／實驗／圖。所有數字都必須來自 `results/`，不得手填估計值。

| 成員 | 學校／系所 | Email |
|---|---|---|
| 成員 A | TODO | TODO |
| 成員 B | TODO | TODO |
| 成員 C | TODO | TODO |

---

## Abstract

> **TODO**（≤ 100 字）：問題（Collatz 最長鏈、不規則負載、共享記憶化、SIMT 分歧）→ 方法（Pthreads／MPI／CUDA 多種設計）
> → 最重要的 2–3 個量化結果（最佳加速比、dynamic vs block 的 imbalance、persistent vs naive 的 warp 效率）→ 結論。

---

## 1. Introduction

### 1.1 研究動機

**一個定義只有一行、卻需要超級電腦的問題。**
Collatz 函數的規則很簡單：n 是偶數就除以 2，是奇數就變成 3n+1。Collatz 猜想說，從任何正整數出發反覆套用這個規則，最後都會到達 1。
這個猜想至今沒有被證明，數學界只能靠大規模計算一個一個驗證。Barina 把驗證範圍推進到 2⁶⁸ [2]，後來又推進到 2⁷¹ [1]，
過程中從最初的 CPU 演算法到最佳的 GPU 演算法共加速了 1,335 倍，並動用了多台超級電腦上的數千個平行 worker；
更早的 yoyo@home 志願計算計畫也驗證到 87 × 2⁶⁰ [3]。
換句話說，Collatz 計算不是玩具題目，而是一個真實存在、而且高度依賴平行計算的應用。

**一個很小的計算核心，就同時包含三個典型的平行化難題。**
Collatz 最長鏈搜尋的核心只有幾行程式，每個起點之間也沒有資料相依，看起來是「天生可平行」的問題。
但實際平行化時，它會遇到三個在許多真實應用中都會出現的困難：

1. **不規則負載。** 每個起點的工作量（步數）差異極大，而且無法事先預測：
   steps(26) = 10、steps(27) = 111、steps(28) = 18，相鄰的數字可以差到 10 倍以上。
   在 n < 10⁶ 的範圍內，最大步數是 524、平均只有 131.4；即使只看連續 32 個數，最大與最小步數的比值中位數也有 3.8 倍。
   把範圍平均切給各個執行緒，不保證工作量平均，這直接對應到 load balancing 的問題。
   我們使用的叢集每個節點有 4 個大核和 4 個小核（時脈 5.09 GHz 與 3.51 GHz），更讓「平均分配」的假設失效。
2. **共享狀態。** 記憶化（memoization）可以大幅減少計算量：算過的起點記錄下來，之後的軌跡碰到它就能直接結束。
   但這把一個純計算的問題變成了大量的隨機記憶體存取，也引入了共享狀態：
   多個執行緒要共用同一張表嗎？要加鎖嗎？各自建表會讓命中率下降多少？
   記憶化會不會把程式從 compute bound 變成 memory bound，反而讓 scalability 變差？
   而且工作分配的方式會改變「哪些值先被算出來」，進而影響其他執行緒的命中率——分配策略和共享狀態之間有交互作用。
3. **SIMT 分歧。** 各起點互相獨立，很適合 GPU；但 GPU 的一個 warp 有 32 個 thread 同步執行，必須等步數最多的那個 thread 算完。
   用我們的模型（`tools/warp_efficiency.py`）計算，N = 10⁶ 時最直接的 GPU 寫法理論上只有約 57% 的 lane 在做有用的工作，
   將近一半的算力被分歧浪費掉。

**三種平行技術各自對應到不同的問題。**
Pthreads 讓我們直接控制共享記憶體下的工作分配與同步（RQ1–RQ3）；
MPI 讓我們面對分散式記憶體：記憶化表要各自建立還是廣播、靜態分配和 master-worker 動態分配各有什麼代價（RQ4）；
CUDA 則讓我們量化 SIMT 分歧，並驗證 persistent threads 能不能改善（RQ5）。
三種技術解的是同一個問題、要得到同一組答案，所以它們之間的比較是公平的。

**答案可以精確驗證。**
Collatz 計算全部是整數運算，每個版本的三個輸出（best_n、best_steps、sum_steps）必須和標準答案完全一致，沒有浮點誤差的空間。
標準答案可以和公開資料交叉確認（OEIS A006877 [5]），我們也另外寫了一個獨立的 Python 實作驗證小規模的答案。
這讓所有效能比較都建立在「結果確定正確」的基礎上：任何版本只要有一個輸出不對，就不拿它的時間做比較。

**問題規模可以自由調整，也會遇到真實的工程問題。**
搜尋上限 N 可以從 10⁶ 調整到 10¹⁰，讓每次執行落在數秒到數十秒之間，方便做 strong／weak scaling。
規模變大時也會遇到真實的問題，例如 64-bit 溢位：起點 8,528,817,511（小於 10¹⁰）的軌跡最高達到 2⁶⁴ 的 98.4%，
起點 12,327,829,503 就已經超過 2⁶⁴。

**本專題的定位。**
我們不追求打破驗證紀錄，而是在小規模（N ≤ 10¹⁰）上，把各個設計決策的影響拆開來系統性地量化：
工作分配策略、記憶化表的設計、MPI 的分配與通訊方式、GPU 的執行模型，以及演算法優化與平行化各自的貢獻。
這些取捨不只存在於 Collatz：任何「工作量不規則、可以重用中間結果、適合 GPU 但有分歧」的應用都會遇到同樣的問題。

**圖 1**：n 與 steps(n) 的散佈圖（N = 10⁶ 或 10⁷，可抽樣）。
圖說：步數分布極不規則，相鄰起點的工作量差異很大。**TODO**：平台、N。

### 1.2 研究問題與貢獻

本專題研究三個典型的平行化難題：

1. **不規則負載**：工作分配策略（block／cyclic／dynamic、chunk 大小）的影響
2. **共享狀態**：記憶化表在多執行緒／多 process 下的設計（同步、命中率、記憶體頻寬）
3. **SIMT 分歧**：GPU 的 warp 必須等待步數最多的 lane

貢獻：

- **TODO** RQ1：三種分配的 imbalance 與時間（E2）
- **TODO** RQ2：四種記憶化設計的命中率與加速比（E3）
- **TODO** RQ3：分配策略會影響共享表的命中率（E4）
- **TODO** RQ4：MPI 靜態分配 vs master-worker；分散式記憶化的取捨；自訂 `MPI_Op`（E5）
- **TODO** RQ5：warp divergence 的理論與實測損失；persistent threads 的改善（E6、E7）
- **TODO** RQ6：演算法優化與平行化各自的貢獻（E1、E8）

---

## 2. Background

### 2.1 Collatz 函數與步數

> **TODO**：定義 T(n)、steps(n)（steps(1) = 0、steps(27) = 111）；搜尋範圍 1 ≤ n < N；
> 輸出 best_n（同步數取較小的 n）、best_steps、sum_steps。

### 2.2 記憶化

> **TODO**：`uint16_t` 表、0 代表未知；循序版「n < s 時查表」的規則；表大小 M 與 cache 的關係。

### 2.3 演算法優化

> **TODO**：(3n+1)/2 合併步（算 2 步）、ctz 一次去掉 k 個 2（算 k 步）、
> k 步查表 T^k(2^k·a + b) = 3^c(b)·a + T^k(b)（Terras [7]）。所有優化都還原成標準步數。

### 2.4 64-bit 溢位

> **TODO**：規格原本以為 n < 10¹⁰ 的軌跡最大值遠小於 2⁶⁴，實際上 n = 8,528,817,511 的最大值是 1.814×10¹⁹（2⁶⁴ 的 98.4%），
> n = 12,327,829,503 已經會溢位。說明檢查方式與成本（E1 的 nocheck 對照）；
> k 步查表不會算出中間的峰值，所以能精確算出後者（543 步）。

---

## 3. Proposed Solution

**圖 2**：系統方塊圖。工作分配 → 計算核心（含記憶化）→ 歸約，標出 Pthreads／MPI／CUDA 各自的位置。

### 3.1 工作分配策略

> **TODO**：block、cyclic（以 chunk 為單位）、dynamic（atomic 計數器）；
> 為什麼 dynamic 能同時吸收不規則負載與本平台的大小核差異。

### 3.2 記憶化設計（Pthreads）

> **TODO**：T1 不記憶化、T2 私有表、T3 共享表（relaxed atomic；良性 race 的正確性論證，引用 `docs/design_decisions.md` §1）、
> T4 兩階段（barrier 之後唯讀）。每種設計的記憶體用量與預期命中率。

### 3.3 MPI 設計

> **TODO**：M1 block、M2 cyclic、M3 master-worker（請求訊息順便帶回部分結果；master 是否參與計算）、
> M4 hybrid（`MPI_THREAD_FUNNELED`）。分散式記憶化：不記憶化／各 rank 自己建表／rank 0 建表後廣播。
> 自訂 MPI 型別與 `MPI_Op` 的 argmax 歸約。

### 3.4 CUDA 設計

> **TODO**：C1 grid-stride；C2 persistent threads + 攤平成單層的迴圈（為什麼巢狀迴圈不夠）；
> C3 唯讀記憶化表（`__ldg`）；C4 合併步 + `__ffsll`。
> 歸約：warp shuffle + 每個 warp 一次 atomic；`(steps << 40) | (2^40 − 1 − n)` 這個 64-bit key 讓一次 `atomicMax` 同時處理 tie-break。

### 3.5 語言選擇

> **TODO**：Pthreads 回答 RQ1–RQ3（共享記憶體下的同步與分配）；MPI 回答 RQ4（分散式記憶體、通訊與動態分配）；CUDA 回答 RQ5（SIMT）。

---

## 4. Experimental Methodology

**表 1：實驗平台**

| 項目 | 內容 |
|---|---|
| CPU 叢集 | nova：7 節點 × AMD Ryzen AI 7 350（4 × Zen 5 @ 5.09 GHz + 4 × Zen 5c @ 3.51 GHz，無 SMT），30 GB，1 GbE |
| 編譯器／MPI | gcc 13.3 `-O3 -march=native`；Open MPI 5.0.10 |
| GPU | **TODO**：型號、CUDA 版本、driver、host CPU |

> **TODO**：
> - N 與 M 的選擇（讓單次執行在數秒到數十秒之間）
> - 計時範圍：total／compute／setup／comm 的定義（見 `docs/design_decisions.md` §6）
> - 每個設定 1 次 warm-up + 5 次量測，報告中位數與標準差
> - 綁核方式（`CZ_PIN`）
> - 正確性：所有結果都與 `tests/expected.csv` 完全一致才採用

---

## 5. Results

每個小節的格式：圖表 → 觀察 → 解釋。

### 5.1 RQ6（循序部分）：演算法優化的貢獻

**圖 3**：S0 → S1 → S2 → S3 的時間（E1），含不同 M。**TODO**：平台、N。

> **TODO**：觀察 → 解釋。溢位檢查的成本（nocheck 對照）；最佳的 k。

### 5.2 RQ1：負載平衡

**圖 4**：三種分配 × chunk 的時間與 imbalance；各執行緒的工作量長條圖（E2）。

> **TODO**：觀察 → 解釋。block 在大小核平台上的不平衡；chunk 太小時 atomic 的競爭。

### 5.3 RQ2：記憶化設計

**圖 5**：T1–T4 的 speedup 曲線 + 命中率曲線（E3）。

> **TODO**：觀察 → 解釋。命中率、記憶體用量、是否變成 memory bound（`perf stat` 的 cache miss）。

### 5.4 RQ3：分配 × 記憶化的交互作用

**圖 6**：分配方式 × 命中率（E4）。

> **TODO**：觀察 → 解釋。

### 5.5 RQ4：MPI

**圖 7**：strong／weak scaling；master-worker 的 chunk 掃描；三種記憶化做法（E5）。

> **TODO**：觀察 → 解釋。通訊時間佔比、廣播 2M bytes 的成本 vs 各自建表、master 參與計算的影響。

### 5.6 RQ5：GPU 分歧

**圖 8**：理論（`tools/warp_efficiency.py`）vs 實測（ncu）的 warp 效率；C1 vs C2（E6、E7）。

> **TODO**：觀察 → 解釋。64-bit 運算的成本（ncu 指令統計）；記憶化在 GPU 上是否仍有效。

### 5.7 RQ7：跨平台總比較

**表 2：各平台最佳版本（E8）**

| 版本 | 時間 (s) | 相對 S0 | 相對 S2 |
|---|---:|---:|---:|
| S2（循序） | TODO | TODO | 1.00 |
| 最佳 Pthreads | TODO | TODO | TODO |
| 最佳 MPI（TODO 節點數） | TODO | TODO | TODO |
| 最佳 CUDA | TODO | TODO | TODO |

> **TODO**：與 related work 做數量級比較（說明硬體與規模的差異）。

---

## 6. Challenges

> **TODO**：
> - 良性 race 的正確性論證
> - tie-break 在各層歸約中的一致性（執行緒合併、`MPI_Op`、GPU key）
> - 64-bit 溢位（規格原本的假設不成立）
> - GPU 上 64-bit 運算的成本
> - warp divergence
> - 大小核造成的負載不平衡

---

## 7. Related Work

> **TODO**：
> - Barina 的收斂驗證：2⁶⁸ [2]；2⁷¹，CPU → GPU 共加速 1,335 倍 [1]
> - yoyo@home（87 × 2⁶⁰）[3]
> - Roosendaal 的紀錄整理 [4]；OEIS A006877 [5]；Lagarias 的綜述 [6]；k 步查表的理論基礎 [7]
> - 本專題的差異：小規模，系統性比較設計取捨

---

## 8. Contributions of Each Member

| 成員 | 貢獻 |
|---|---|
| A | TODO |
| B | TODO |
| C | TODO |

---

## 9. Conclusion and Future Work

> **TODO**：結論（每個 RQ 一句話）；未來工作：128-bit 路徑、多 GPU、收斂驗證模式（mod 2^k 篩）、GPU 上的 k 步查表。

---

## References

> 標「TODO 確認」的項目還沒對照原文，正式繳交前要確認卷期、頁碼、DOI。

1. David Barina. 2025. Improved verification limit for the convergence of the Collatz conjecture. *The Journal of Supercomputing*. **TODO 確認**：標題、卷期、文章編號、DOI。
2. David Barina. 2021. Convergence verification of the Collatz problem. *The Journal of Supercomputing* 77, 2681–2688. **TODO 確認**卷期頁碼。
3. yoyo@home. 2017. Collatz Conjecture project (verification to 87 × 2⁶⁰). https://www.rechenkraft.net/yoyo/ **TODO 確認**網址與年份。
4. Eric Roosendaal. On the 3x+1 problem. http://www.ericr.nl/wondrous/
5. OEIS Foundation Inc. Sequence A006877. The On-Line Encyclopedia of Integer Sequences. https://oeis.org/A006877
6. Jeffrey C. Lagarias. 1985. The 3x+1 Problem and Its Generalizations. *The American Mathematical Monthly* 92, 1, 3–23.
7. Riho Terras. 1976. A stopping time problem on the positive integers. *Acta Arithmetica* 30, 241–252.
