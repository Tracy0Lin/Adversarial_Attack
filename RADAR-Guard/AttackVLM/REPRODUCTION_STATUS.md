# AttackVLM 重建狀態（2026-12-06，依本 repo 內容）

| 目標 | 目前能做什麼 | 尚缺或待驗收 |
| --- | --- | --- |
| CPU 核對報告數字 | `scripts/verify_reported_numbers.py` 從已保存的 OOF CSV 與 JSON 重算六組第一階段混淆矩陣、AUROC，並核對三模型的自然與壓力情境 ASR、純攻擊沿用結果 | 只驗算已存結果，不重新推論圖片或重訓每一折 |
| 三模型 SVM 參數 | `models/` 有每情境五折檔與另訓的部署 SVM；`scripts/train_deployment_svm.py`、`scripts/score_detector_features.py` 是不依賴原主機路徑的 CPU 入口 | 全資料部署檔沒有獨立外部測試成績 |
| BLIP 單張攻擊及防禦 | `runtime/blip/tools/run_attack_cli.py`、`defend_cli.py` 已交付 | 需 LAVIS、CLIP、相容權重與 GPU；尚無乾淨 GPU 主機的端到端重測紀錄 |
| GIT／ViT-GPT2 圖片級執行 | `scripts/formal_runs/` 與 `scripts_original/` 保留了正式執行時的腳本 | 腳本引用當時 `/workspace/projects/couser/AttackVLM_Official_Reproduction`，且原始資料夾結構與本 repo 不同；需要另製可攜執行器並在 GPU 驗證。現有 `score_detector_features.py` 僅接受四維特徵 |
| 四個正式資料集 ZIP | 四份資產已上傳至 Release `vlattack-data-v1`；`data/` 另有 Git LFS 版本與 SHA-256 清單。`scripts/fetch_datasets.py` 優先下載 Release，對完整 SHA-256 驗證後才保存檔案 | 上傳前本機四個副本完整雜湊驗證成功，Release 畫面可見相符的雜湊前綴；仍待別台機器重新下載並核對完整雜湊，以及乾淨環境的下載驗收 |
| 目標影像重建 | `shared_inputs.zip` 含既有 1,000 組來源和配對目標圖 | 未找到產生該批 Stable Diffusion 目標圖的完整來源程式、prompt/seed 執行器；不能宣稱可從頭重建一模一樣的圖片 |
| 十二組濾波選參 | 候選設定在 `results/blip/.../formal/configs/sss_formal_ssa_grid.json`；另從原主機找回 18 支 SSS 來源腳本，其中 16 支本次補入 `scripts_original/formal_tests/`。它們包含十二組影像生成、21 句描述、IQP、SP、SSS 的五折選參與第二階段單獨處理的 CIDEr 計算；來源雜湊與流程見 [SSS_SOURCES.md](SSS_SOURCES.md) | 目前 repo 缺正式校準 manifest、4,200 筆描述與 IQP 中間結果及五折排名；原始程式寫死主機絕對路徑，尚無可攜啟動器及乾淨環境重跑紀錄。原始碼找回不等於可重算或驗收選參結果 |
| 三情境及消融 | `results/` 保留正式輸出與分流；GIT／ViT-GPT2 自然、壓力腳本及 BLIP 消融資料可供追溯 | 缺整體啟動／彙整程式；BLIP 之外的三策略消融不能由現有結果冒充。純攻擊是壓力測試攻擊側的重用 |
| AttackVLM 環境 | `runtime/blip/environment/requirements.reference.txt` 是舊環境清點 | 尚需可在**全新 GPU 環境成功安裝**的鎖版環境檔與驗收記錄，不能把清點檔當成一鍵安裝配方 |

本頁明確區分「結果可以 CPU 驗算」與「從頭重做實驗」。若找到舊主機遺失的來源程式，請保留來源檔與 SHA-256，另提供可攜入口，先驗證再更新本表。原始結果與腳本快照不可因路徑修正而覆寫。
