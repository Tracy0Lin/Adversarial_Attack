# AttackVLM 交付資料

本目錄是 RADAR-Guard 畢業專題中的 AttackVLM 分支，涵蓋 BLIP、ViT-GPT2 與 GIT-large-COCO 的攻擊、偵測、防禦和三種情境的正式紀錄。VLAttack 與網頁平台由小組其他目錄交付。

## 從哪裡開始

- [MU.md](MU.md)：資料驗證、環境、BLIP 單張攻擊／防禦與模型重建的操作步驟。
- [SDS_AttackVLM.md](SDS_AttackVLM.md)：本分支的模組、資料流與網頁介面。
- [DATASETS.md](DATASETS.md)：四個資料 ZIP 的組成與情境定義。
- [MODELS.md](MODELS.md)：SVM 評估模型、部署模型及外部預訓練權重的區別。
- [REPORT_SOURCES.md](REPORT_SOURCES.md)：報告數字對應的正式結果、情境名稱與 CPU 驗算指令。
- [REPRODUCTION_STATUS.md](REPRODUCTION_STATUS.md)：目前可重建範圍，以及從頭重跑仍缺少的程式與驗收。
- [GPU_SMOKE_AUDIT.md](GPU_SMOKE_AUDIT.md)：原主機每模型各一組自然與壓力情境圖片的描述重跑，以及四情境共 8,000 筆已保存描述的 CLIP 特徵與部署分流核對結果及限制。
- [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md)：原主機 BLIP 自然情境 0028 的單張中風險修復圖片及修復後描述比對。
- [environment/README.md](environment/README.md)：原 GPU 實驗環境的完整套件快照、候選安裝指令與新環境驗收邊界。
- [SSS_SOURCES.md](SSS_SOURCES.md)：找回的 BLIP 十二組濾波、五折選參、第二階段與 CIDEr 原始程式、已保存的校準結果及仍待驗收的環節。
- [SD14_SOURCES.md](SD14_SOURCES.md)：正式 1,000 張目標圖的生成程式、prompt、seed、執行紀錄與配對雜湊。
- [scripts/verify_sss_calibration.py](scripts/verify_sss_calibration.py)：從保存的 4,200 筆逐案數值在 CPU 重算十二組濾波的五折排名及留出折結果。
- [scripts/fetch_datasets.py](scripts/fetch_datasets.py)：優先從已發布的 `vlattack-data-v1` Release 取得四份 AttackVLM ZIP，逐份核對 SHA-256；Git LFS 為後備來源。

| 位置 | 內容 |
| --- | --- |
| `runtime/blip/` | BLIP 單張攻擊、防禦與分類器匯出工具；包含正式參考特徵及原腳本。 |
| `scripts_original/` | BLIP、ViT-GPT2、GIT 的正式來源腳本快照；找回的 SSS 程式雜湊見 `sss_recovered_sources_sha256.json`。 |
| `scripts_original/formal_runs/` | GIT／ViT-GPT2 正式輸出中保存的攻擊、描述、特徵與評估腳本；原樣快照，不能直接當作可攜入口。 |
| `scripts/generate_cross_model_captions.py` | 新整理的 GIT／ViT-GPT2 21 句描述入口；輸入、輸出路徑由參數指定，各一組已在原主機 GPU 與舊描述逐句比對。 |
| `scripts/extract_cross_model_features.py` | 從上述 JSON 擷取 CLIP ViT-B/32 四維角距特徵；原主機四情境各 2,000 筆正式已保存描述的重編碼結果與正式特徵逐值相同。 |
| `scripts/score_cross_model_batch.py` | 將四維特徵交給同模型、同情境的已驗證部署 SVM 批次分流；輸出不等於五折評估或修復成效。 |
| `scripts/audits/four_scenario_reencode_audit_20261207.py` | 原 GPU 主機四情境重編碼稽核腳本快照；需要原主機的正式描述檔與暫存入口路徑。 |
| `scripts/audits/stress_image_caption_smoke_20261207.py` | 原 GPU 主機壓力情境雙模型單組圖片與正式描述比對；先核對 ZIP 與原始圖片 SHA-256。 |
| `scripts/audits/blip_medium_repair_smoke_20261207.py` | 原 GPU 主機 BLIP 自然情境 0028 的留出折分流、修復圖片與描述稽核；僅此單張。 |
| `models/blip/` | 自然、壓力情境各五個五折模型及一個另行訓練的部署模型。 |
| `models/git/`、`models/vitgpt2/` | 各情境五折評估模型，以及自然、壓力情境各一個全資料部署 SVM。 |
| `scripts/train_deployment_svm.py`、`scripts/score_detector_features.py` | GIT／ViT-GPT2 部署 SVM 匯出及四維特徵計分工具。 |
| `results/` | BLIP、GIT、ViT-GPT2 的正式特徵、清單與主要結果。 |
| `data/` | 正常圖、攻擊圖、來源圖與目標圖的 ZIP，以及 ZIP SHA-256。 |

GIT／ViT-GPT2 自然及壓力情境的四份**已保存描述**已在原 GPU 主機上各重算 2,000 筆特徵；與正式特徵、部署風險及分流相比，四組均為零差異。詳見 [GPU_SMOKE_AUDIT.md](GPU_SMOKE_AUDIT.md)；這項核對沒有從全部圖片重新產生描述。

BLIP 另以自然情境 0028 的正式攻擊圖在原 GPU 主機重跑中風險防禦；修復圖片 SHA-256 和修復後描述都與正式紀錄相同，風險分數有 `0.00021200907430329874` 的差距但仍分流修復。詳見 [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md)。

此交付保留了原實驗腳本及結果；部分原始 JSON 和 GIT／ViT-GPT2 正式腳本含當時遠端主機的絕對路徑。移到別台電腦重跑時須按 [MU.md](MU.md) 調整路徑和依賴。第三方 BLIP、CLIP、GIT、ViT-GPT2 預訓練大模型權重不在此目錄；交付的模型參數是本專題訓練的 SVM。報告中的五折數值只對應五折評估模型，不代表另行訓練的部署模型成效。
