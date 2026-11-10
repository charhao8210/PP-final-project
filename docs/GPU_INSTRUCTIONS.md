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

## 4. 在 GPU 上執行（約 10–15 分鐘）

```bash
srun --gres=gpu:nvidia:1 -c 4 -t 30 scripts/gpu_run.sh
```

- 腳本會依序：記錄環境 → 編譯 → **正確性測試**（沒有全部通過就停止，不會拿錯的版本量時間）→ E6 → E7 → ncu → 打包。
- 如果 `-t 30` 超過 gpu4 的時間限制，改成分段跑：
  ```bash
  srun --gres=gpu:nvidia:1 -c 4 -t 10 scripts/gpu_run.sh test
  srun --gres=gpu:nvidia:1 -c 4 -t 10 scripts/gpu_run.sh e6
  srun --gres=gpu:nvidia:1 -c 4 -t 10 scripts/gpu_run.sh e7
  srun --gres=gpu:nvidia:1 -c 4 -t 10 scripts/gpu_run.sh ncu
  ```
- `ncu` 可能因為權限不足而失敗（`ERR_NVGPUCTRPERM`），這不影響其他結果，報告會改用理論模型。
- 最後一行會印出結果檔名，例如 `results/gpu_gpu4_20261111_103000.tar.gz`。輸入 `exit` 回到 nova。

## 5. 把結果帶回 nova

```bash
cd ~/final_project
scp -P 3022 'pp26s116@140.114.87.67:~/collatz/results/gpu_*.tar.gz' results/
tar xzf results/gpu_*.tar.gz
```

完成後跟 Claude 說「GPU 結果帶回來了」，它會畫圖並把 E6、E7 寫進報告。

---

## （可選）交給 gpu4 上的 Claude 代勞

如果你在 gpu4 的 VS Code 裡也開了 Claude Code，可以把下面這段貼給它（它看不到 nova 的對話紀錄）：

```
我是清大 PP2026 的學生（pp26s116），期末專題是 Collatz 最長鏈的平行計算。
程式碼已經解壓在 ~/collatz（從 nova 用 git archive 打包過來的）。請幫我：
1. module load cuda，然後在 ~/collatz 執行：srun --gres=gpu:nvidia:1 -c 4 -t 30 scripts/gpu_run.sh
   （時間限制不夠就分段：test、e6、e7、ncu）
2. 正確性測試必須全部通過才繼續；有失敗就停下來告訴我錯誤訊息，不要修改程式碼。
3. 不要修改任何程式或實驗設定，只負責執行。完成後告訴我 results/ 底下產生的 gpu_*.tar.gz 檔名。
```
