# 分工

> 三人各認領一種平行工具（Pthreads／MPI／CUDA）。程式、實驗、報告初稿已經完成，
> 所以分工的意思是：**每個人負責把自己的部分弄懂、能 demo、能回答問題、重跑確認、校對報告、做簡報**。
> 姓名填在 §0 的表裡；報告 §1、§9 也要一起改。

## 0. 成員

| 代號 | 認領 | 姓名（學號） |
|---|---|---|
| A | Pthreads | TODO |
| B | MPI | TODO |
| C | CUDA | TODO |

## 1. 總表

| | **A：Pthreads** | **B：MPI** | **C：CUDA** |
|---|---|---|---|
| 程式 | `common/cz_threads.h`、`pthread/collatz_pthread.c`；`common/collatz_common.h` 中的合併結果（`cz_acc_*`、`cz_better`）、比對標準答案（`cz_check_expected`）、`cz_range`（noinline） | `mpi/collatz_mpi.c`（自訂型別與 `MPI_Op`、master-worker、三種分散式記憶化、hybrid） | `cuda/collatz_cuda.cu`、`tools/steps_dump.c`、`tools/warp_efficiency.py`；`common/collatz_common.h` 中算步數的部分（`cz_steps`、記憶化、合併步、ctz、k 步查表 `cz_ktable_init`、溢位檢查）、`serial/collatz_serial.c` |
| 實驗 | E2、E3、E4 | E5、**E8** | E6、E7、**E1** |
| 報告 | §5.4、§5.5、§5.8；§3 正確性；§6.1–6.3 實驗環境與量測方法；§6.4.2–6.4.4 | §5.6；§2 前言；§6.4.5、§6.4.8；§6.5 綜合討論；§8 相關研究與 References 確認；§10 結論 | §5.1–5.3、§5.7；§6.4.1、§6.4.6、§6.4.7 |
| 其他 | 測試（`scripts/test.sh`、`tests/expected.csv`、`tools/verify.py`、`tools/gen_expected.py`）；`scripts/lib.sh`、`scripts/run_all.sh` | 整合 §1、§9、Appendix A 與簡報；簡報開場與結尾 | gpu4 上的測試與實驗（`scripts/gpu_run.sh`、`docs/GPU_INSTRUCTIONS.md`） |
| §7 Challenges | 1 不加鎖的共用表、2 同步數取小的 n、4 編譯器機器碼、5 大小核、6 中 `sbatch` 不限制 CPU | 6 中 UCX 版 Open MPI、8 master 也幫忙算 | 3 64-bit 溢位、7 用 perf 確認違反直覺的結果 |
| 畫圖（`tools/plot_results.py`） | fig03–fig08 | fig09–fig12、fig15 | fig01、fig02、fig13、fig14、fig16 |

## 2. 為什麼這樣分

- **E2–E4、E5、E6–E7** 直接跟著各自的工具。
- **E1 → C**：E7 就是「GPU 上的 E1」（表的大小 M、有沒有合併步和 ctz），C3／C4 就是 S1／S2 的優化搬到 GPU；
  E6 的估計也是用循序版的迴圈次數（`steps_dump`）算的。兩邊可以直接對照：
  - 合併步效果比預期小：CPU 上是分支猜錯（E1 第 2 點），GPU 上是每一圈要做的事變多（E7 第 6 點）。
  - 有記憶化時加 ctz 變慢：CPU 上是 cache miss（E1 第 6 點），GPU 上是建表變慢（E7 第 8 點）。
  - 表越大越快：CPU（E1 第 5 點）、GPU（E7 第 8 點）。
- **E8 → B**：最好的 CPU 做法是 hybrid 2×8 + 各自建表（E5 第 10、12 點），E8 的兩台機器部分就是 MPI job。
  E8 要整合三方的結果（單機 T3 來自 A、GPU 來自 C），所以綜合討論和結論也給 B；前言和結論同一個人寫，比較能前後呼應。
- **工作量**：

  | | 分析要點 | 表 | 圖 | Slurm job | 另外負責 |
  |---|---|---|---|---|---|
  | A | 15 | 6 | 6 | 13 | 正確性、量測方法 |
  | B | 16 | 6 | 5 | 12 | 前言、相關研究、結論、整合 |
  | C | 19 | 8 | 4 | 8 + gpu4 11 | 程式最多，沒有額外的寫作 |

## 3. 每個人要做的事

1. **讀懂自己負責的程式**，能邊 demo 邊解釋。
2. **重跑確認**：用自己的 nova 帳號，自己負責的實驗至少重跑一個 part，確認數字和報告一致
   （每人 16 顆 CPU 的上限是分開算的，三人可以同時跑）。用法寫在每個 `scripts/exp_E*.sh` 開頭，例如
   `sbatch -p mixed -N1 -n1 -c8 -t 10 scripts/exp_E3.sh memo_shared`。
3. **校對報告**中自己負責的段落，看不懂的地方用自己的話改寫。下面幾點特別要能解釋：

   | 負責 | 要能解釋的地方 |
   |---|---|
   | A | E2 加第 5 個執行緒（第一個小核）時 block 變慢；E3 T3 和 T4 一樣快；E4 block 讓共用表效果少一半；§5.5 不加鎖為什麼答案還是對的 |
   | B | E5 master 也幫忙算反而慢 2 倍；跨機器時各自建表比傳過去快；E8 演算法和平行化可以相乘 |
   | C | E1 「S0 + ctz」比「S0 + 合併步 + ctz」快（分支猜錯）；拿掉溢位檢查反而慢；有記憶化時加 ctz 變慢（cache 預先搬資料）；E6 估計 64% vs ncu 45% |

4. **簡報**：各講自己負責的部分；B 負責開場（題目、研究問題）和結尾（E8、結論）並整合投影片。
5. **§9 與 Appendix A**：寫自己實際做了什麼。Appendix A 已經寫明程式與初稿是 AI 協助寫的，§9 要和它一致。

## 4. 報告剩下的 TODO

| 項目 | 負責 |
|---|---|
| §1 成員姓名與學號 | B（每人提供自己的） |
| §9 每個人的貢獻 | 各寫自己的一列，B 整合 |
| Appendix A「我們做的事」 | 各寫自己的，B 整合 |
| References 1–3 對照原文（卷期、頁碼、DOI） | B |
