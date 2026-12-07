# GIT／ViT-GPT2 GPU 驗收紀錄（2026-12-07）

本頁分別記錄原實驗主機上 GIT、ViT-GPT2 各一組自然情境及壓力情境 Clean／MF-tt 圖片的描述重跑，以及四種情境各 1,000 組**已保存描述**的 CLIP 重編碼與部署分流核對。執行者在終端機逐步執行並回傳輸出；測試輸出暫存於 `/home/couser/AttackVLM_gpu_smoke/`。四情境重編碼沒有重新對全部圖片產生描述，也沒有執行第二階段修復。

## 環境與輸入

- 原環境：`/workspace/projects/couser/environments/attackvlm/bin/python`，Python 3.9.25、PyTorch 2.5.1+cu121，GPU NVIDIA RTX A4000；CLIP ViT-B/32 權重由 `/home/couser/.cache/clip/ViT-B-32.pt` 載入。
- GIT `microsoft/git-large-coco` revision `b644b0b41274649f87de8846fa15f9a22dad7583`；ViT-GPT2 `nlpconnect/vit-gpt2-image-captioning` revision `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`，均使用已快取權重及 `--local-files-only`。
- 從各自 `data/{git,vitgpt2}_dataset.zip` 僅取 `natural/{clean,mftt}/class0/0001.png`；兩模型的兩張圖片均與正式特徵紀錄中的 `source_path` 圖片逐張 SHA-256 相同。
- 新入口：`scripts/generate_cross_model_captions.py` → `scripts/extract_cross_model_features.py` → `scripts/score_cross_model_batch.py`；舊描述入口對照原實驗 `run_{git,vitgpt2}_stage1_captions.py`，以相同兩張圖片和 `--count 1` 重跑；GIT 舊特徵程式則從封存的 `extract_features_adapted.py` 在記憶體內改為一組輸入執行，原檔未修改。部署模型與 manifest 取自此交付目錄的自然情境模型。

## 單組圖片級核對

| 模型 | 42 句新／舊描述 | 與正式自然情境保存的 42 句 | 12 項特徵：目前舊程式重算對新程式 | 新特徵對正式保存的最大絕對差 |
| --- | ---: | ---: | ---: | --- |
| GIT-large-COCO | 42／42 相同 | 42／42 相同 | Clean、MF-tt 均為 0 | Clean `1.1966260575486942e-05`；MF-tt `1.1564449642065266e-06` |
| ViT-GPT2 | 42／42 相同 | 42／42 相同 | 未另跑舊特徵程式 | Clean、MF-tt 均為 0 |

GIT 新特徵程式用同一份描述與 CLIP 權重連續重跑兩次，兩筆各 12 項特徵最大差均為 0。當前執行的 GIT 舊特徵程式與新程式結果也完全相同；它們在**單組測試**中對早先保存的正式特徵有上述小幅差異。**目前無法從現有證據判定單組差異的原因**；下方的全量已保存描述重編碼則提供另一組逐值核對結果。

| 模型與圖片 | 正式特徵用部署 SVM 計分 | 新特徵用同一 SVM 計分 | 兩次動作 |
| --- | ---: | ---: | --- |
| GIT Clean | `0.3705880947507094` | `0.37064301906608826` | medium／repair |
| GIT MF-tt | `0.2692872214526073` | `0.2692872522215767` | low／pass |
| ViT-GPT2 Clean | `0.26898028120175066` | `0.26898028120175066` | low／pass |
| ViT-GPT2 MF-tt | `0.8393784781277333` | `0.8393784781277333` | high／block |

新批次計分入口在原 Python 環境讀取 GIT 與 ViT-GPT2 的正式自然情境部署 joblib，分別輸出兩筆，風險值和單筆 `integration.detector.score_features` 一致；輸出明記 `report_oof_metrics_apply=false` 與 `second_stage_repair_performed=false`。由於腳本為測試暫放在 `/home/couser/AttackVLM_gpu_smoke/`，執行時以 `PYTHONPATH` 指向交付目錄的 `runtime/blip`；放在正式 `AttackVLM/scripts/` 目錄時不需此設定。

## 壓力情境單組圖片描述核對

[stress_image_caption_smoke_20261207.py](scripts/audits/stress_image_caption_smoke_20261207.py) 在原主機先從 GIT／ViT-GPT2 各自的正式資料 ZIP 取壓力情境第一組 Clean／MF-tt 圖片，逐張以 SHA-256 核對原始正式描述紀錄中的 `source_path` 圖片；兩模型都通過後才呼叫同一個 `scripts/generate_cross_model_captions.py` 入口。兩組圖片各重算 21 + 21 句，逐句對照原主機已保存的正式壓力情境描述：

| 模型 | 新描述對正式保存描述 | 不同句數 |
| --- | ---: | ---: |
| GIT-large-COCO／壓力 | 42／42 相同 | 0 |
| ViT-GPT2／壓力 | 42／42 相同 | 0 |

原主機回報 `ATTACKVLM_STRESS_IMAGE_CAPTIONS_EXACT`；逐模型影像 SHA-256、正式描述檔 SHA-256、輸出描述檔 SHA-256 及逐句差異數保存於 `results/stress_image_caption_smoke_audit_20261207.json`。稽核腳本的預設路徑指向原主機及 `/home/couser/AttackVLM_gpu_smoke/`，可用參數指定其他位置。這是各模型**一組圖片**對保存描述的核對；未在壓力情境重新執行舊版描述生成器，也未重跑全部 1,000 組圖片。

## 四情境已保存描述重編碼

原主機使用 [four_scenario_reencode_audit_20261207.py](scripts/audits/four_scenario_reencode_audit_20261207.py)，先核對四份正式描述、正式特徵、部署 SVM 及既有重編碼輸出的來源與形狀，再以同一個 `scripts/extract_cross_model_features.py` 和 CLIP ViT-B/32 權重補算 GIT／ViT-GPT2 壓力情境；自然情境的兩份完整重編碼已存在並經重新核對。該稽核腳本保留原主機固定路徑，需要原主機正式描述與 `/home/couser/AttackVLM_gpu_smoke/` 中的新入口，並非全新主機的免設定入口。每組各有 1,000 組配對、2,000 筆 Clean／MF-tt 紀錄。逐筆比對 `features_all`、`features_rotation`、`features_resize` 每組四項特徵，並用**相同的全資料部署 SVM**分別為舊、新特徵計算風險及分流。

| 模型／情境 | 紀錄數 | 12 項特徵最大絕對差 | 有差異紀錄 | 部署風險分數最大差 | 分流改變 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GIT／自然 | 2,000 | 0 | 0 | 0 | 0 |
| ViT-GPT2／自然 | 2,000 | 0 | 0 | 0 | 0 |
| GIT／壓力 | 2,000 | 0 | 0 | 0 | 0 |
| ViT-GPT2／壓力 | 2,000 | 0 | 0 | 0 | 0 |

終端機最後回報 `ATTACKVLM_SAVED_CAPTION_REENCODE_EXACT`，JSON 保存於原主機 `/home/couser/AttackVLM_gpu_smoke/four_scenario_saved_caption_audit.json`；該檔含四份輸入描述、正式／重編碼特徵和部署模型的 SHA-256，亦明記 `deployment_scores_are_oof_metrics=false`、`second_stage_repair_performed=false`。單組 GIT 結果與早先正式特徵存在上述小幅差異；本次用完整已保存描述批次重編碼時，所有 GIT 正式特徵卻逐值相同。兩次核對採不同輸入集合，**不能據此斷定單組差異的成因**。將 JSON 收進 repository 後的交付路徑為 `results/cross_model_saved_caption_audit_20261207.json`。

## 尚待驗收

圖片級重新產生描述目前完成每模型各 **1 組自然、1 組壓力情境配對**；其餘每情境 999 組圖片的描述推論、圖片級完整五折 OOF 重播、GIT／ViT-GPT2 的 Medium 圖片第二階段修復、純攻擊結果彙整及全新 GPU 環境的安裝與端到端測試均尚未完成。BLIP 另完成自然情境單張 0028 的 Medium 修復圖片及描述重跑，見 [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md)，不代表跨模型修復已完成。四情境完整特徵驗收使用了正式**已保存描述**。部署模型使用全部訓練資料；本頁的分流核對不是獨立測試成績，也不能取代報告中的五折指標。
