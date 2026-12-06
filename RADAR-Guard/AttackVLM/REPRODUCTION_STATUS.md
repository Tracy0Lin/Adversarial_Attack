# AttackVLM 重建狀態（2026-12-06，依本 repo 內容）

| 目標 | 目前能做什麼 | 尚缺或待驗收 |
| --- | --- | --- |
| CPU 核對報告數字 | `scripts/verify_reported_numbers.py` 從已保存的 OOF CSV 與 JSON 重算六組第一階段混淆矩陣、AUROC，並核對三模型的自然與壓力情境 ASR、純攻擊沿用結果 | 只驗算已存結果，不重新推論圖片或重訓每一折 |
| 三模型 SVM 參數 | `models/` 有每情境五折檔與另訓的部署 SVM；`scripts/train_deployment_svm.py`、`scripts/score_detector_features.py` 是不依賴原主機路徑的 CPU 入口 | 全資料部署檔沒有獨立外部測試成績 |
| BLIP 單張攻擊及防禦 | `runtime/blip/tools/run_attack_cli.py`、`defend_cli.py` 已交付 | 需 LAVIS、CLIP、相容權重與 GPU；尚無乾淨 GPU 主機的端到端重測紀錄 |
| GIT／ViT-GPT2 圖片級執行 | 歷史腳本原樣移到 `scripts_original/formal_runs/`；新 `scripts/generate_cross_model_captions.py` 以命令列指定圖片及輸出路徑、固定模型 revision，已通過 CPU 配對檢查與 21 變體資料結構檢查。`scripts/extract_cross_model_features.py` 新增描述資料檢查及 CLIP ViT-B/32 四維特徵擷取入口；角距公式在 CPU 與舊函式比對通過。`scripts/score_cross_model_batch.py` 以相符部署 SVM 批次分流，四份已保存特徵通過格式檢查 | 圖片→描述→CLIP 的新入口尚未在 GPU 與原結果逐筆比對；完整五折重播、第二階段修復與三情境總表仍缺可攜整體流程。部署分流輸出不能替代五折成績或完整防禦 |
| 四個正式資料集 ZIP | 四份資產已上傳至 Release `vlattack-data-v1`；`data/` 另有 Git LFS 版本與 SHA-256 清單。`scripts/fetch_datasets.py` 優先下載 Release，對完整 SHA-256 驗證後才保存檔案 | 上傳前本機四個副本完整雜湊驗證成功，Release 畫面可見相符的雜湊前綴；仍待別台機器重新下載並核對完整雜湊，以及乾淨環境的下載驗收 |
| 目標影像重建 | 找回 SD v1.4 正式生成器、1,000 行 prompt、manifest、正式執行日誌及配對 SHA-256；`scripts/verify_sd14_targets.py` 在 CPU 核對 1,000 組 prompt／seed／檔名及日誌。2026-12-06 在 Windows clone 從 `shared_inputs.zip` 解壓目標圖後，以 `--paired-dir` 逐張比對，回傳 1,000/1,000 張 SHA-256 通過；詳見 [SD14_SOURCES.md](SD14_SOURCES.md) | 原始生成器仍依賴舊主機的 SD 原始碼、checkpoint 與絕對路徑；尚未在全新 GPU 環境重生並逐像素驗收 |
| 十二組濾波選參 | 找回的 18 支 SSS 原始腳本、14 份正式校準檔與逐檔 SHA-256 已交付。`scripts/verify_sss_calibration.py` 在 CPU 上重新計算 60 筆五折排名、選參、350 筆留出折結果並與保存檔核對；五折皆選 `bilateral_strong`。原始 SSS 程式另含 IQP、SP、SSS 與第二階段單獨處理的 CIDEr 計算；詳見 [SSS_SOURCES.md](SSS_SOURCES.md) | CPU 驗算只使用已產生的描述與品質分數；經濾波中間圖片未交付，原始 GPU 腳本還有舊主機絕對路徑，尚未在乾淨環境由圖片重跑 BLIP／CLIP／IQP，也未重測 CIDEr |
| 三情境及消融 | `results/` 保留正式輸出與分流；GIT／ViT-GPT2 自然、壓力腳本及 BLIP 消融資料可供追溯 | 缺整體啟動／彙整程式；BLIP 之外的三策略消融不能由現有結果冒充。純攻擊是壓力測試攻擊側的重用 |
| AttackVLM 環境 | `environment/requirements.original-freeze.txt` 收錄原主機 164 筆套件版本及公開來源；`environment/README.md` 記錄安裝候選指令與驗收步驟。原環境 Python 3.9.25，圖片流程套件可匯入，CUDA 可用、1 張 GPU | 原環境 `pip check` 回報 `decord 0.6.0 is not supported on this platform`；尚未在**全新 GPU 環境**完成安裝、相依性與單張圖片端到端驗收。快照不是已驗收的鎖檔 |

本頁明確區分「結果可以 CPU 驗算」與「從頭重做實驗」。若找到舊主機遺失的來源程式，請保留來源檔與 SHA-256，另提供可攜入口，先驗證再更新本表。原始結果與腳本快照不可因路徑修正而覆寫。
