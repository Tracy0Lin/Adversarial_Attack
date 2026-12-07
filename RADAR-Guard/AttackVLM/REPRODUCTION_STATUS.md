# AttackVLM 重建狀態（2026-12-07，依本 repo 與原主機 GPU 驗收）

| 目標 | 目前能做什麼 | 尚缺或待驗收 |
| --- | --- | --- |
| CPU 核對報告數字 | `scripts/verify_reported_numbers.py` 從已保存的 OOF CSV 與 JSON 重算六組第一階段混淆矩陣、AUROC，並核對三模型的自然與壓力情境 ASR、純攻擊沿用結果 | 只驗算已存結果，不重新推論圖片或重訓每一折 |
| 三模型 SVM 參數 | `models/` 有每情境五折檔與另訓的部署 SVM；`scripts/train_deployment_svm.py`、`scripts/score_detector_features.py` 是不依賴原主機路徑的 CPU 入口 | 全資料部署檔沒有獨立外部測試成績 |
| BLIP 單張攻擊及防禦 | `runtime/blip/tools/run_attack_cli.py`、`defend_cli.py` 已交付。自然情境正式攻擊圖 0028 在原主機 GPU 以留出折 4 重跑防禦：風險 `0.7056674166739859 → 0.7054554075996826`，仍為 repair；修復圖 SHA-256 和最終描述與正式紀錄相同；見 [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md) | 單張防禦沒有重新生成 MF-ii／MF-tt 攻擊，也未重算 ASR；仍需全新 GPU 主機及攻擊至防禦的完整重測 |
| GIT／ViT-GPT2 圖片級執行及已保存描述重編碼 | 歷史腳本原樣移到 `scripts_original/formal_runs/`。新描述入口在原主機 GPU 對每模型各 **1 組自然、1 組壓力**配對重跑：自然新／舊描述各 42／42 相同；壓力 ZIP 圖片與正式來源 SHA-256 相同，新描述對正式保存描述各 42／42 相同。GIT 自然單組對歷史特徵最大差 `1.20e-05`，但分流不變。另對 GIT／ViT-GPT2 自然及壓力情境各 1,000 組已保存描述重編碼，四組各 2,000 筆的四維特徵、部署風險分數及分流與正式保存值全部逐值相同；見 [GPU_SMOKE_AUDIT.md](GPU_SMOKE_AUDIT.md) | 其餘每情境 999 組圖片的**描述重新推論**尚未驗收，也未在全新 GPU 環境驗收；完整五折重播、第二階段修復與三情境總表仍缺可攜整體流程。部署分流核對不能替代五折成績或完整防禦 |
| 四個正式資料集 ZIP | 四份資產已上傳至 Release `vlattack-data-v1`；`data/` 另有 Git LFS 版本與 SHA-256 清單。`scripts/fetch_datasets.py` 優先下載 Release，對完整 SHA-256 驗證後才保存檔案 | 上傳前本機四個副本完整雜湊驗證成功，Release 畫面可見相符的雜湊前綴；仍待別台機器重新下載並核對完整雜湊，以及乾淨環境的下載驗收 |
| 目標影像重建 | 找回 SD v1.4 正式生成器、1,000 行 prompt、manifest、正式執行日誌及配對 SHA-256；`scripts/verify_sd14_targets.py` 在 CPU 核對 1,000 組 prompt／seed／檔名及日誌。2026-12-06 在 Windows clone 從 `shared_inputs.zip` 解壓目標圖後，以 `--paired-dir` 逐張比對，回傳 1,000/1,000 張 SHA-256 通過；詳見 [SD14_SOURCES.md](SD14_SOURCES.md) | 原始生成器仍依賴舊主機的 SD 原始碼、checkpoint 與絕對路徑；尚未在全新 GPU 環境重生並逐像素驗收 |
| 十二組濾波選參 | 找回的 18 支 SSS 原始腳本、14 份正式校準檔與逐檔 SHA-256 已交付。`scripts/verify_sss_calibration.py` 在 CPU 上重新計算 60 筆五折排名、選參、350 筆留出折結果並與保存檔核對；五折皆選 `bilateral_strong`。另在原 GPU 主機將自然情境 0028 重新濾波及產生描述，與保存圖片和描述相同；詳見 [SSS_SOURCES.md](SSS_SOURCES.md)、[BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md) | CPU 全組驗算只使用已產生的描述與品質分數；除單張外，其餘經濾波中間圖片未重新生成，尚未在乾淨環境由圖片重跑 BLIP／CLIP／IQP，也未重測 CIDEr 或整體 ASR |
| 三情境及消融 | `results/` 保留正式輸出與分流；GIT／ViT-GPT2 自然、壓力腳本及 BLIP 消融資料可供追溯 | 缺整體啟動／彙整程式；BLIP 之外的三策略消融不能由現有結果冒充。純攻擊是壓力測試攻擊側的重用 |
| AttackVLM 環境 | `environment/requirements.original-freeze.txt` 收錄原主機 164 筆套件版本及公開來源；`environment/README.md` 記錄安裝候選指令與驗收步驟。原環境 Python 3.9.25，圖片流程套件可匯入，CUDA 可用、1 張 GPU | 原環境 `pip check` 回報 `decord 0.6.0 is not supported on this platform`；尚未在**全新 GPU 環境**完成安裝、相依性與單張圖片端到端驗收。快照不是已驗收的鎖檔 |

本頁明確區分「結果可以 CPU 驗算」與「從頭重做實驗」。若找到舊主機遺失的來源程式，請保留來源檔與 SHA-256，另提供可攜入口，先驗證再更新本表。原始結果與腳本快照不可因路徑修正而覆寫。
