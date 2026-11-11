# GPU 實驗操作說明（E6、E7）

nova 叢集沒有 NVIDIA GPU，CUDA 的部分要到課程的 GPU server（gpu4，`140.114.87.67:3022`）上跑。
全部只要 5 個步驟，在 VS Code 的終端機（連在 nova 上）依序貼上即可。

## 1. 在 nova 上打包程式碼

```bash
cd ~/final_project
git archive --format=tar.gz -o ~/collatz_gpu.tar.gz HEAD
```

## 2. 傳到 gpu4

```bash
scp -P 3022 ~/collatz_gpu.tar.gz pp26s116@140.114.87.67:~/
```

（lab3 時已經把 nova 的 SSH key 裝到 gpu4，所以不用輸入密碼。）

## 3. 登入 gpu4、解壓縮

```bash
ssh -p 3022 pp26s116@140.114.87.67
mkdir -p ~/collatz && tar xzf ~/collatz_gpu.tar.gz -C ~/collatz && cd ~/collatz
module load cuda          # cuda／rocm／nvhpc 互斥，只載入 cuda
```

## 4. 在 GPU 上執行（約 20–30 分鐘）

gpu4 的限制：每個 job 最多 **5 分鐘**、每張 GPU 最多 **2 顆 CPU**、同時最多 2 個 job。
所以先在 shell 裡編譯，再把實驗切成 11 段、一段一段送：

```bash
scripts/gpu_run.sh build      # 編譯（不需要 srun）；看到 build OK 再繼續
nohup bash -c 'for p in test e6_B64 e6_B128 e6_B256 e6_B512 e6_B1024 e7_naive_none e7_naive_mergectz e7_persistent_none e7_persistent_mergectz ncu; do
  echo "=== $p $(date +%T)"
  srun --gres=gpu:nvidia:1 -c 2 -t 5 scripts/gpu_run.sh $p || { echo "=== $p FAILED"; break; }
done; echo "=== ALL DONE"' > gpu_all.log 2>&1 &
tail -f gpu_all.log           # 看進度；Ctrl+C 只會停止「看」，不會停止實驗
```

- 第一段 `test` 是**正確性測試**，沒有全部通過就會停止，不會拿錯的版本量時間。
- 任何一段失敗（例如超過 5 分鐘）也會停止，`gpu_all.log` 最後會寫 `=== <段名> FAILED`。把最後 30 行貼給 Claude。
- `ncu` 可能因為權限不足而失敗（`ERR_NVGPUCTRPERM`），這不影響其他結果，報告會改用理論模型。
- 看到 `=== ALL DONE` 就完成了。每一段都會打包一次結果，**最後一個** `results/gpu_*.tar.gz` 包含全部資料。

## 5. 把結果帶回 nova

```bash
cd ~/final_project
f=$(ssh -p 3022 pp26s116@140.114.87.67 'ls -t ~/collatz/results/gpu_*.tar.gz | head -1')   # 最後一個 = 全部資料
scp -P 3022 "pp26s116@140.114.87.67:$f" results/ && tar xzf "results/$(basename "$f")" && echo "OK: $f"
```

完成後跟 Claude 說「GPU 結果帶回來了」，它會畫圖並把 E6、E7 寫進報告。

---

## （可選）交給 gpu4 上的 Claude 代勞

如果你在 gpu4 上也能用 Claude Code（在 gpu4 的終端機輸入 `claude`），可以把下面這段貼給它（它看不到 nova 的對話紀錄）：

```
我是清大 PP2026 的學生（pp26s116），期末專題是 Collatz 最長鏈的平行計算。程式碼已經解壓在 ~/collatz。
請照 ~/collatz/docs/GPU_INSTRUCTIONS.md 的第 4 節執行（先 module load cuda）。
規則：不要修改任何程式碼或實驗設定，只負責執行；正確性測試沒通過或任何一段失敗就停下來，把 gpu_all.log 最後 30 行給我看。
完成後告訴我最後一個 results/gpu_*.tar.gz 的完整路徑。
```
