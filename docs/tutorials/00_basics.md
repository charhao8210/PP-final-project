# 00 共同基礎（三個人都要看）

## 一頁摘要

- 題目：在 1 ≤ n < N 裡，找出 Collatz 步數最多的起點；步數一樣時取比較小的 n；另外輸出全部步數的總和（用來檢查有沒有算錯）。
- 所有 CPU 版本（循序、Pthreads、MPI）都呼叫同一個「算一個數字的步數」的函式 `cz_steps()`。
  各版本的差別只在「怎麼把數字分給工作者」和「怎麼把結果合併」。
- 每次執行都會自動和 `tests/expected.csv` 的標準答案比對，輸出的最後一欄是 `OK` 才算對。

---

## 1. 題目

### 1.1 Collatz 規則與步數

- n 是偶數 → n / 2；n 是奇數 → 3n + 1。一直做到 n 變成 1。
- **steps(n)** = 做了幾次。例如 steps(1) = 0、steps(6) = 8（6→3→10→5→16→8→4→2→1）、steps(27) = 111。

### 1.2 要輸出的三個值

| 輸出 | 意思 |
|---|---|
| `best_n` | 1 ≤ n < N 中步數最多的 n。**步數一樣多時取比較小的 n**（例如 N = 56 時，54 和 55 都是 112 步，答案是 54） |
| `best_steps` | best_n 的步數 |
| `sum_steps` | 所有 steps(n) 的總和。只要有一個數字算錯，總和幾乎一定會不一樣，所以拿來檢查正確性 |

N = 10⁹ 的答案：best_n = 670,617,279、best_steps = 986。

### 1.3 為什麼平行化不簡單（報告 §2.1）

1. **工作量不平均、事先不知道**：steps(27) = 111，但 steps(28) = 18。數字越大，平均步數越多。
2. **nova 的大小核**：每台 4 個大核（CPU 0、2、4、6，5.09 GHz）+ 4 個小核（CPU 1、3、5、7，3.51 GHz），小核只有大核的 **0.72 倍速**。
3. **共用記憶化表**：很多執行緒要不要共用同一張表？要不要加鎖？
4. **GPU 的 warp**：32 個 thread 一起執行，一個數字特別長，其他 31 個都要等。

---

## 2. 專案結構

```
common/collatz_common.h   所有 CPU 版本共用：算步數、合併規則、參數、輸出（A、C 各負責一部分）
common/cz_threads.h       Pthreads 執行緒團隊（A；B 的 hybrid 也用它）
serial/collatz_serial.c   循序 S0–S3（C）
pthread/collatz_pthread.c Pthreads T1–T4（A）
mpi/collatz_mpi.c         MPI M1–M4（B）
cuda/collatz_cuda.cu      CUDA C1–C4（C）
tools/                    verify.py（比對答案）、steps_dump + warp_efficiency.py（GPU 估計）、plot_results.py（畫圖）
scripts/                  test.sh（正確性測試）、exp_E1.sh … exp_E8.sh（實驗）、run_all.sh、gpu_run.sh
tests/expected.csv        標準答案
results/raw/              實驗原始資料（CSV）；results/plots/ 圖
```

---

## 3. 共用的計算核心 `cz_steps()`

位置：`common/collatz_common.h:251`。**每個人都要看懂這個函式的骨架**，細節（合併步、ctz、k 步查表）由 C 負責深入。

```c
while (n != 1) {
    if (n < M && (!below_only || n < s)) {          // 1. 能不能查表？
        v = memo[n];                                 //    用 atomic 讀（見 §3.2）
        if (v) { steps += v; break; }                //    查到：加上去，結束
    }
    if (kbits && (n >> kbits)) { ...; continue; }    // 2. k 步查表（S3），一次跳 k 步
    if (n & 1) { 檢查溢位; n = 3n+1 或 (3n+1)/2 }      // 3. 奇數
    else if (ctz) { 一次除掉所有尾端的 2 }             // 4. 偶數（ctz）
    else { n >>= 1; }                                //    偶數（一次除 2）
}
```

### 3.1 記憶化（memoization）

- `memo[n]` 存 steps(n)，**0 代表還不知道**（只有 steps(1) = 0，而迴圈走到 1 就停了，不會去查 memo[1]，所以不會搞混）。
- 每個數字的步數都小於 65,536，所以用 `uint16_t`（2 bytes）。M = 10⁸ 時表是 200 MB，比 16 MB 的 L3 cache 大很多。
- 算完起點 s 後寫回：`cz_memo_store()`（`collatz_common.h:302`）。

### 3.2 兩種查表規則（`below_only`）

| 規則 | 用在 | 原因 |
|---|---|---|
| `below_only = 1`：只有 n < s 才查 | 循序版、CPU 上建表 | 從小到大算，比 s 小的數一定算過了，查了一定有 |
| `below_only = 0`：只要 n < M 就查，非 0 才用 | 所有平行版 | 表不是照順序填的：比 s 小的不一定算過，比 s 大的可能已經被別人算好 |

### 3.3 溢位檢查

- 3n+1 可能超過 64-bit。`CZ_OVF_LIMIT = (2⁶⁴ − 2) / 3`（`collatz_common.h:180`），n 超過就報錯、exit code 3。
- 題目原本說 n < 10¹⁰ 不會溢位，**這是錯的**：起點 12,327,829,503 途中最大到 2.07×10¹⁹，超過 2⁶⁴（報告 §7 第 3 點）。

### 3.4 合併規則 `cz_better()`（全專案只定義在這裡）

```c
// collatz_common.h:328
return s1 > s2 || (s1 == s2 && n1 < n2);   // 步數多的贏；一樣多時 n 小的贏
```

- `cz_acc` 是「累加器」：best_n、best_steps、sum、count（`collatz_common.h:313`）。
- `cz_acc_add()` 加入一個數字；`cz_acc_merge()` 合併兩個累加器。執行緒、MPI、GPU 最後都要遵守同一條規則。
- best_n 的初值是 `UINT64_MAX`，所以任何真的數字都會比它好。

### 3.5 `cz_range()`：處理一段範圍

```c
// collatz_common.h:356
__attribute__((noinline)) static void cz_range(ctx, lo, hi, out, count)
    for s in [lo, hi): st = cz_steps(s); cz_memo_store(s, st); if (count) cz_acc_add(s, st);
```

- 所有版本（循序、block、cyclic、dynamic、MPI）最後都呼叫它。`count = 0` 表示「只建表、不算進答案」。
- 為什麼要 `noinline`：見 A 的教學 §6（報告 §5.8）。簡單說：讓所有版本跑**同一份機器碼**，比較才公平。

---

## 4. 編譯、執行、看輸出

### 4.1 在 nova 上

```bash
make            # 編譯 serial、pthread、mpi、tools → bin/
make test       # 正確性測試，約 1 分鐘
```

**量時間一定要在計算節點上**（用 `srun` 或 `sbatch`），而且要自己綁核（見 A 的教學）。登入節點只能拿來編譯和跑小測試。

### 4.2 常用參數

| 參數 | 意思 |
|---|---|
| `-N <n>` | 搜尋 1 ≤ n < N（可寫 `1e9`） |
| `-M <m>` | 記憶化表涵蓋 n < M（0 = 不記憶化；超過 N 會自動截到 N） |
| `-T <t>` | 執行緒數 |
| `-s block\|cyclic\|dynamic` | 分法（MPI 的 dynamic = master-worker） |
| `-c <chunk>` | 每塊幾個數字（GPU persistent：每次拿幾個） |
| `--variant <v>` | 版本，例如 `s2`、`shared`、`local`、`persistent` |
| `--opt merge,ctz,ktable=K,ldg` | 演算法改進（`none` = 全關） |
| `-q` | 只印 CSV 那一行 |

### 4.3 例子

```bash
bin/collatz_serial -N 1e6 --variant s2
# N=1000000 best_n=837799 best_steps=524 sum_steps=131434272 (0.0xx s)
# CSV,serial,s2+merge+ctz,1000000,1000000,1,1,-1,-1,-1,-1,...,837799,524,131434272,...,OK
```

CSV 欄位（`CZ_CSV_HEADER`，`collatz_common.h:421`）裡最重要的：

| 欄位 | 意思 |
|---|---|
| `total_s` | setup + compute（MPI 另外加 comm） |
| `compute_s` | 算數字的時間（GPU 是 kernel 時間；MPI 是最慢 rank 的計算時間） |
| `setup_s` | 配置記憶體、建表的時間 |
| `comm_s` | MPI 傳訊息、等別人的時間 |
| `memo_lookups`／`memo_hits` | 查表幾次、查到幾次 |
| `imbalance` | 最慢的工作者 ÷ 平均；1.0 = 大家同時做完 |
| `correct` | 和標準答案比對：`OK`／`WRONG`／`N/A`（N 不在表裡） |

---

## 5. 正確性怎麼保證

1. **標準答案**（`tests/expected.csv`）：小的 N 用 `tools/gen_expected.py` 算（Python 大整數、和 C 程式完全不共用程式碼）；
   10⁶–10⁹ 和題目給的一樣；實驗另外用到的 N，用 S2 和 S3（兩種不同的演算法）各算一次，一樣才放進去。
2. **每次執行都比對**：`cz_check_expected()`（`collatz_common.h:381`），結果放在 CSV 最後一欄。
3. **`make test`**：1,506 組（各版本 × 分法 × 執行緒數／rank 數 × 邊界情況），細節在 A 的教學 §7。
4. 實驗腳本（`scripts/lib.sh` 的 `bench`）每次量測都看最後一欄，不是 `OK` 會印警告。報告裡所有數據都是 `OK` 的。

---

## 6. 實驗怎麼量（報告 §6.2）

- 每組設定先跑 1 次暖身（不記錄），再跑 5 次，報告**中位數**。
- 結果寫在 `results/raw/<實驗>_<part>.csv`，`tools/plot_results.py` 讀它們畫圖。
- Slurm 限制：每個 job 最多 10 分鐘，每人同時最多 16 顆 CPU（= 2 台）；gpu4 每個 job 最多 5 分鐘。
  所以每個實驗都切成好幾個 part，每個 part 一個 job。

| 實驗 | 誰 | 內容 |
|---|---|---|
| E1 | C | 循序：每個演算法改進各快多少 |
| E2 | A | 不記憶化：三種分法、chunk、大小核 |
| E3 | A | 四種記憶化做法 |
| E4 | A | 分法對共用表的影響 |
| E5 | B | MPI：rank 數、master-worker、多台機器的記憶化、hybrid |
| E6 | C | GPU：thread 互相等多少、persistent threads |
| E7 | C | GPU：記憶化、合併步和 ctz |
| E8 | B | 最好的組合 |

---

## 7. 每個人都該會回答的問題

**Q：為什麼要輸出 sum_steps？**
A：只看 best_n 的話，算錯很多數字也可能剛好答案一樣。總和會受到每一個數字影響，算錯一個就幾乎一定不同，所以拿來檢查。

**Q：步數一樣時為什麼取比較小的 n？**
A：題目規定，讓答案唯一。平行時不同工作者可能各找到一個步數一樣的 n，合併時必須用同一條規則（`cz_better`），否則答案會因為執行順序而不同。測試特別用了 N = 56（54、55 都是 112 步）。

**Q：記憶化表為什麼用 0 代表「不知道」？**
A：只有 steps(1) = 0，但迴圈走到 1 就停了，不會去查 memo[1]；其他數字的步數都 ≥ 1。所以 0 不會被誤認成真的步數。

**Q：怎麼確定平行版的答案是對的？**
A：每次執行都和標準答案比對三個值，必須完全一樣（整數，不允許誤差）；`make test` 1,506 組全部通過。
