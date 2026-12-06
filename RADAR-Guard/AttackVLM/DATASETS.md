# 資料集與配對說明

每個 ZIP 內的 `DATASET_INFO.json` 列出實際圖片數量；`data/SHA256SUMS.txt` 可驗證 ZIP 完整性。ZIP 內使用相對路徑。分類器的標籤為 Clean=0、MF-tt=1；圖片資料夾中的 `class0` 是既有攻擊腳本的索引目錄，不能單獨解讀成分類標籤。

## 取得方式與完整性檢查

本次交付的四個 ZIP 仍以 Git LFS 追蹤。補強清單另規劃將**相同位元組**以以下名稱放到 GitHub Release `vlattack-data-v1`；在 Release 實際上傳且 SHA-256 驗證完成前，請以現有 LFS 資料為準，不要把規劃中的資產當成已上傳。

| Git LFS 中的檔名 | 規劃的 Release 資產名稱 |
| --- | --- |
| `shared_inputs.zip` | `attackvlm_shared_inputs.zip` |
| `blip_dataset.zip` | `attackvlm_blip_dataset.zip` |
| `vitgpt2_dataset.zip` | `attackvlm_vitgpt2_dataset.zip` |
| `git_dataset.zip` | `attackvlm_git_dataset.zip` |

從本目錄執行 `python3 scripts/fetch_datasets.py --list` 可列出四個 ZIP 的 SHA-256；`python3 scripts/fetch_datasets.py --all` 會先嘗試 Release，若尚未上傳則嘗試 Git LFS，**每檔比對 `data/SHA256SUMS.txt` 後**才顯示 OK。只需其中一份可用 `--only blip_dataset.zip`；離線核對已下載資料則用 `--verify`。腳本需要 Git LFS；若 Release 有資產還會使用已登入的 GitHub CLI (`gh`)。該腳本僅處理 AttackVLM 四份資料，不取代全組規劃中的 `tools/fetch_assets.py`。

| ZIP | 內容 | 圖片數 |
| --- | --- | ---: |
| `shared_inputs.zip` | COCO 來源圖、配對的 SD 1.4 目標圖、原始配對清單 | 1,000＋1,000 |
| `blip_dataset.zip` | 自然情境 Clean／MF-ii／MF-tt；壓力情境 Clean／Attack | 每組 1,000，共 5,000 |
| `vitgpt2_dataset.zip` | 自然情境 Clean／MF-ii／MF-tt；壓力情境 Clean／Attack | 每組 1,000，共 5,000 |
| `git_dataset.zip` | 自然情境 Clean／MF-ii／MF-tt；確認成功樣本的 Clean／Attack 及原始選樣清單 | 每組 1,000，共 5,000 |

自然情境使用原始配對樣本；壓力情境使用已成功攻擊的樣本與相應正常圖，兩者不可混成同一份統計。BLIP、ViT-GPT2 的純攻擊情境沿用各自壓力情境的 `stress/attack`；GIT 的純攻擊情境沿用 `stress/attack/class0`，結果清單在 `results/`。ViT-GPT2 的兩組攻擊圖片已逐檔 SHA-256 核對相同；BLIP 也已逐檔核對相同。

原始清單及部分結果 JSON 保留遠端實驗時的 `/workspace/projects/couser/...` 絕對路徑，僅供追溯，移到其他主機後不能直接以其中路徑開檔。讀取圖片時請使用 ZIP 中的相對路徑；重跑實驗要重新指定本機資料根目錄。來源影像與生成目標圖涉及上游資料及模型條款，使用或再散布時應核對對應來源規範。
