# BLIP SSS 原始程式與校準資料

本頁只記錄 AttackVLM 的 BLIP 圖片描述實驗。2026-12-06 從原主機取回 `AttackVLM_SSS_sources_20261206.tar.gz`，包含 18 支 Python 原始檔；16 支是本 repo 原先缺少的檔案，另 2 支與既有的第二階段單獨處理圖片、描述腳本逐位元相同。檔案完整 SHA-256、位元組數及重複狀態見 [`scripts_original/sss_recovered_sources_sha256.json`](scripts_original/sss_recovered_sources_sha256.json)。新收錄檔案保持原貌，未修改其中的舊主機路徑。

## 正式 12 組設定的原始流程

以下相對路徑均從 `scripts_original/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/scripts/` 開始。候選設定在 `results/blip/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/formal/configs/sss_formal_ssa_grid.json`：共 12 組，包含只作為基準的 `identity` 和 11 組濾波設定。

| 順序 | 原始腳本 | 讀取與產出 |
| --- | --- | --- |
| 1 | `generate_sss_formal_medium_images.py` | 讀正式 medium 校準 manifest 及 12 組設定，生成 384×384 候選圖，輸出 `sss_formal_medium350_images_manifest.json`。 |
| 2 | `generate_sss_formal_medium_captions.py` | 讀候選圖 manifest，以 BLIP 產生每張 21 句描述，合併為 `sss_formal_medium350_grid_21captions.json`；原腳本檢查 4,200 筆、共 88,200 句。 |
| 3 | `evaluate_sss_formal_iqp.py` | 讀候選圖，算 IQP 及其影像品質分量，輸出 `sss_formal_medium350_iqp_metrics.json` 與逐圖 CSV。 |
| 4 | `evaluate_sss_formal_complete.py` | 讀 4,200 筆描述及 IQP，計算目標達成、語義保留 SP、ΔASR 與幾何平均 SSS；對每個留出折，只用另四折為非 `identity` 設定排名，輸出逐案 CSV、五折排名 CSV、留出折結果 CSV 和總結 JSON。 |

第 4 步的選參分數為 `SSS = (ΔASR × IQP × SP)^(1/3)`。腳本把 `identity` 當攻擊成功率基準，正式選項排除 `identity`；每個留出折的選擇使用另外四折的紀錄。`CIDEr` 並非上述 12 組選參的其中一軸：找回的 `evaluate_sss_stage2_alone_complete.py` 和壓力情境的同名腳本會另算描述的 CIDEr 與嚴重下降情況。`generate_sss_smoke_*`、`evaluate_sss_smoke_*` 是先前的小規模檢查；壓力情境 `stage2_alone_candidate434/` 還有 434 候選對應的影像、描述與 IQP 腳本。

## 保存的正式結果與 CPU 驗算

14 份校準來源檔已按 `results/blip/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/formal/` 原有階層保存；原本已有的設定 JSON 與原主機版本逐位元相同，另外補入其餘 13 份。來源壓縮檔與逐檔 SHA-256 見 [`sss_calibration_sources_sha256.json`](results/blip/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/formal/sss_calibration_sources_sha256.json)。其中包含 medium350 輸入 manifest、4,200 筆候選圖 manifest、4,200 筆每張 21 句描述、4,200 筆 IQP、4,200 筆合併逐案分數、60 筆五折排名、350 筆留出折結果，以及 12 組設定摘要。

從本目錄執行 `python3 scripts/verify_sss_calibration.py`：只用 Python 標準函式庫，先核對 14 份來源雜湊、設定與中間檔鍵值，再依合併逐案 CSV **重新計算**每一折的 12 組 SSS、排名與非 `identity` 選擇，對照保存的五折 CSV／JSON，最後重算 350 筆留出折 ASR、IQP、SP，並核對 12 組摘要。Windows 的 `git apply` 若改變來源檔 LF／CRLF，程式會核對換行正規化後的 SHA-256 並列出檔案數；提交前可執行 `python3 scripts/verify_sss_calibration.py --restore-original-newlines`，只有內容一致時才會還原原封存位元組。核對所得：五折全部選 `bilateral_strong`；五個訓練折評估的平均 SSS 為 `0.8762017813`，平均 ΔASR 約 `88.67%`，平均 ASR `55.90% → 6.34%`；**350 筆留出折**中攻擊側 `220` 筆的成功數為 `123 → 14`，ASR 為 `55.91% → 6.36%`，留出折 IQP=`0.8087134623`、SP=`0.9381156980`。兩組 ASR 的分母及聚合口徑不同，不應互換。

另外，原 GPU 主機對自然情境 0028 的單張正式 MF-tt 圖片重跑 Medium 修復，確認生成圖片 SHA-256 和修復後描述都與正式保存紀錄相同。這是獨立的圖片級單張核對，證據和未重算項目見 [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md)。

## 仍需補強

- 此 CPU 程式只驗算**保存的中間結果**；未從圖片重新執行 BLIP、CLIP、LPIPS、BRISQUE、SSIM 或 CIDEr。除另行驗收的單張 0028 外，4,200 張經濾波的中間圖片未交付，可參考原始影像生成腳本重建，但路徑與相依套件仍須移機調整並以 GPU／實際圖像驗收。
- `scripts_original/` 是**原樣保存的歷史腳本**，絕對路徑仍指向 `/workspace/projects/couser/AttackVLM_Official_Reproduction`；本次增加的是可攜的**結果驗算**入口，不是完整圖像級重跑入口。
- 找回的檔案涵蓋 BLIP SSS；Stable Diffusion 目標影像生成器、GIT／ViT-GPT2 圖片級服務與三情境統一啟動器仍待補齊。
