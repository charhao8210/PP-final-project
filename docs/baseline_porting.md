# 原版移植紀錄（baseline/ported）

來源：`https://github.com/yuhc/gpu-rodinia`，commit `9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4`（Rodinia 3.1）。
`baseline/original/` 原封不動保存；`baseline/ported/` 只做「能在 CUDA 12 / gcc 13 編譯執行」與「計時、驗證輸出」所需的修改。
所有修改在原始碼中都以 `[PORT]` 標記，可用 `grep -rn '\[PORT\]' baseline/ported` 列出；
差異可用 `diff -r --strip-trailing-cr baseline/original baseline/ported` 檢視。

**原則：不做任何效能優化。** 下表「效能影響」一欄評估每項修改是否改變被量測的時間。

## 1. 先讀原始碼得到的事實（與規格 §3 的差異）

| 規格描述 | 原始碼實際情形 | 影響 |
|---|---|---|
| 收斂「最多 500 輪」 | CUDA／OpenMP：`do {…} while (delta > threshold && loop++ < 500)` → **最多 501 輪**；**serial 版完全沒有上限**（`while (delta > threshold)`） | 我們的版本與 CUDA／OpenMP 一致（501）；ported serial 保留「無上限」 |
| OpenMP `-b` 是旗標 | getopt 字串為 `"i:k:t:b:n:?"`，**`-b` 需要一個參數**，會吞掉下一個 token | 呼叫時一律寫 `-b 1`；不修改原始碼 |
| 每輪多餘搬移：membership H2D、群中心兩次複製、3 個 texture 重新綁定 | 屬實；此外 **`t_features_flipped`、`t_clusters` 與 `clusters_d` 在啟用的程式路徑中完全沒有被 kernel 讀取**（kernel 只讀 `t_features` 與 `c_clusters`） | 多餘工作比規格列的還多，V1 一併移除 |
| 群中心累加 | 三個版本的 `new_centers` 都是 **float** 累加 | N 大時與 double 參考版有可量測差異（見 docs/verification.md） |
| — | 讀二進位檔用**單一次 `read()`**；Linux 單次 `read()` 上限約 2.1 GB → N=10⁷、D≥64 的檔案會被**靜默截斷** | 正確性 bug，ported 修正（見下表 P-4） |
| — | CUDA kernel 的索引 `point_id + j*npoints` 是 32-bit int，**N·D > 2³¹ 時溢位**；1D linear texture 也有 2²⁷ 元素上限（N·D ≤ 134M） | 原版能處理的最大規模受 texture 上限限制（2²⁷ 或 2²⁸ 個元素，依 GPU 而定，見 §4）。**E1 的 N=10⁷、D=34（3.4×10⁸）兩種上限都超過** → 見 §4 |
| — | `cluster.c` 中 `rms_err()` 回傳 float 卻存進 `int rmse` | 只影響 `-r`，我們不使用 |
| — | 部分檔案是 CRLF、部分 LF 混用 | ported/cuda 統一轉成 LF（純格式） |
| — | 原版附帶的 `unistd.h` 是 IBM AIX 的標頭，`kmeans.c` 並未 include，`read()` 是隱式宣告 | ported 補上 `read()` 的正確原型 |

## 2. CUDA 版（baseline/ported/cuda）

| # | 修改 | 原因 | 效能影響 |
|---|---|---|---|
| C-1 | `texture<float,1,…>` 全域 texture reference + `cudaBindTexture` → **texture object**（`cudaCreateTextureObject`，以 kernel 參數傳入，`tex1Dfetch<float>`） | CUDA 12 已移除 texture reference，原版無法編譯（實測 nvcc 12.6：5 個 error） | kernel 讀取路徑仍走 texture cache，與原版相同。原版每輪 bind 3 次 → ported 每輪 create 3 個物件、本輪結束 destroy 3 個；host 端 API 成本同量級，另外記錄於 stderr（`texture-object setup per iter`） |
| C-2 | `cudaMemcpyToSymbol("c_clusters", …)` → `cudaMemcpyToSymbol(c_clusters, …)` | 字串 symbol 自 CUDA 5 起不支援 | 無 |
| C-3 | `cudaThreadSynchronize()` → `cudaDeviceSynchronize()` | 已棄用 | 無（語意相同） |
| C-4 | `cudaSetDevice(1)` 寫死 → `-d <id>`，預設 0；保留每輪呼叫一次 | 一般機器只有一張卡 | 無 |
| C-5 | 啟動時 `cudaFree(0)` 建立 context | 規格 §6.4：context 建立不算進計時 | 無（移出計時範圍） |
| C-6 | 所有 CUDA API 包 `CUDA_CHECK`（失敗即中止）；**唯獨 `cudaMemcpyToSymbol` 用 `CUDA_WARN`（只警告）** | 規格 §13-7。`cudaMemcpyToSymbol` 在 K·D > 1088 時會失敗，原版不檢查 → kernel 用錯的群中心、結果靜默錯誤；保留這個行為才能在 E6 展示 bug | 無（只多檢查回傳值，不增加同步） |
| C-7 | cudaEvent 計時：H2D（membership + clusters_d + c_clusters 三次複製）、kernel、D2H；host 計時：texture 設定、CPU 歸約（`kmeansCuda` 內的迴圈 + `kmeans_clustering` 內的求平均） | 規格 §6.4 | 只多了 `cudaEventRecord` 與一次 `cudaEventSynchronize`（在本來就同步的 pageable D2H 之後），不改變執行順序 |
| C-8 | `allocateMemory` 結尾加一次 `cudaDeviceSynchronize()` | 讓 `setup_s` 包含 `invert_mapping` 完成的時間；否則 invert 會被算進第一輪 | 只影響第一輪：原版第一輪會包含 invert kernel 的時間，ported 把它歸到 setup |
| C-9 | `-I <iters>` 固定迭代、`-O <file>` 驗證輸出、CSV 一行 | 規格 §6.3 | 無（輸出在計時範圍外） |
| C-10 | 讀檔改成迴圈 `read()`；大小計算轉 `size_t` | 正確性：單次 `read()` 會截斷 > 2.1 GB 的檔案 | 只影響 I/O（不計時） |
| C-11 | 不再 `-lcuda`；改用 gcc 連結 `-lcudart -lstdc++` | 程式沒有使用 driver API | 無 |

**刻意保留**（就是我們要分析的對象）：每輪 H2D membership、每輪兩份群中心複製、每輪 3 個 texture 設定、CPU 單執行緒歸約、`ASSUMED_NR_CLUSTERS*34` 上限、正方形 2D grid、float 累加。

## 3. OpenMP 與 serial 版（baseline/ported/openmp、baseline/ported/serial）

| # | 修改 | 原因 | 效能影響 |
|---|---|---|---|
| O-1 | 計時：平行區（距離計算 + 各執行緒部分和）→ `kernel_ms`；主執行緒合併 + 求平均 → `cpu_reduce_ms` | 規格 §6.4 | 每輪多 3 次 `clock_gettime`（約 20 ns 級），可忽略 |
| O-2 | `-I`、`-O`、CSV | 規格 §6.3 | 無 |
| O-3 | 讀檔迴圈化、`read()` 原型 | 同 C-10 | 只影響 I/O |
| O-4 | 編譯：保留原版旗標 `-g -fopenmp -O2` 為 `bin/baseline_omp`；**另外**以 `-O3 -march=native` 編同一份程式碼為 `bin/baseline_omp_o3` | 原版旗標是規格 §3.4 列出的問題之一；兩種都量，才能把「編譯旗標的效果」與「程式碼改動（P0–P3）的效果」分開 | 這是兩個獨立的 baseline，報告中會分別列出 |

**刻意保留**：false sharing 的記憶體配置、每輪 `omp_set_num_threads` 與重建 parallel region、主執行緒循序合併、serial 版無迭代上限。

## 4. 待決定：原版的規模上限 vs. 規格 E1 的 N=10⁷

原版 CUDA 用 1D linear texture 讀資料，元素數上限依 GPU 而定（CUDA Programming Guide：多數架構 2²⁷ ≈ 1.34×10⁸，CC 8.6／8.9／9.0 為 2²⁸ ≈ 2.68×10⁸；
**實際值由 `scripts/gpu_run.sh` 查詢 `cudaDevAttrMaxTexture1DLinearWidth`，記錄於 `device_attr.txt`**）；E1 規定的 N=10⁷、D=34 需要 3.4×10⁸ 個元素，兩種上限都超過，
**原版在這個規模根本無法執行**（`cudaCreateTextureObject` 會失敗；原版的 `cudaBindTexture` 也會失敗，只是印一行訊息後繼續，算出錯誤結果）。
選項：(a) E1 改用 N = 10⁵、10⁶、3×10⁶（D=34，皆在上限內）；(b) 保留 10⁷，但原版那一格標「無法執行」並說明原因。
目前預設採用 (a)+(b)：原版比較在上限內的 N 進行；N=10⁷ 只跑我們的版本，原版標示為上限外。這本身也是 V5「移除上限」的動機之一。
