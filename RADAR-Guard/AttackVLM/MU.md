# MU：AttackVLM 操作手冊

以下命令以 Linux 終端機為例；在本目錄執行。`$PY` 應指向與模型相容的實驗環境。既有老師主機使用 `/workspace/projects/couser/environments/attackvlm/bin/python`（Python 3.9.25、scikit-learn 1.6.1）。完整 164 筆 `pip freeze` 快照及待驗收的新環境安裝步驟見 [environment/README.md](environment/README.md)；`runtime/blip/environment/requirements.reference.txt` 只是較早的部分版本清點。BLIP／CLIP 等預訓練權重須由相容上游來源取得；本交付只含專題訓練的 SVM 權重。

## 1. 驗證並解壓資料

```bash
cd /path/to/Adversarial_Attack/RADAR-Guard/AttackVLM
python3 scripts/fetch_datasets.py --all
(cd data && sha256sum -c SHA256SUMS.txt)
mkdir -p extracted/shared extracted/blip extracted/vitgpt2 extracted/git
unzip data/shared_inputs.zip -d extracted/shared
unzip data/blip_dataset.zip -d extracted/blip
unzip data/vitgpt2_dataset.zip -d extracted/vitgpt2
unzip data/git_dataset.zip -d extracted/git
```

資料夾與情境對應見 [DATASETS.md](DATASETS.md)。原始 manifest 和某些 JSON 是實驗主機的絕對路徑，移機後請改用解壓後相對路徑。

要核對 SD1.4 的 1,000 張目標圖來源，執行 `python3 scripts/verify_sd14_targets.py`；解壓上述 `shared_inputs.zip` 後，執行 `python3 scripts/verify_sd14_targets.py --paired-dir extracted/shared/paired_target_images/class0`，才會逐張核對圖片 SHA-256。ZIP 內的實際資料夾叫 `paired_target_images/class0`；正式 prompt、seed、啟動參數與原始碼來源見 [SD14_SOURCES.md](SD14_SOURCES.md)。

四份 AttackVLM ZIP 已發布於 GitHub Release `vlattack-data-v1`。下載程式優先透過已安裝的 GitHub CLI (`gh`) 取得 Release 資產；需要存取權時先執行 `gh auth login`。若 Release 無法下載，才使用 repo 已追蹤的 Git LFS 檔案。若不需要所有圖片，可執行 `python3 scripts/fetch_datasets.py --only git_dataset.zip`；下載狀態以每檔完整 SHA-256 為準。只做 CPU 驗算報告數字時不需下載圖片：`python3 scripts/verify_reported_numbers.py`，數字來源見 [REPORT_SOURCES.md](REPORT_SOURCES.md)。

## 2. BLIP 模型重建與 CPU 檢查

```bash
export PY=/path/to/compatible-attackvlm-env/bin/python
$PY runtime/blip/tools/export_detector_models.py \
  --data-root runtime/blip/reference_data/project \
  --output /tmp/blip_model_reexport \
  --scenario both --include-deployment-model
```

輸出目錄必須不存在。工具以 image ID 配對重建自然／壓力情境五折，與保存的 OOF 預測、margin、risk、分流比對通過後才匯出；另產生兩個全資料部署模型。原始模型已放在 `models/blip/`，一般使用無須重新訓練。部署模型沒有獨立測試成績，不得引用五折 OOF 數字作為其成績。`runtime/blip/integration/detector.py` 可在 CPU 上載入可信的 BLIP joblib；模型與特徵順序、版本不符時會拒絕執行。

## 3. 單張 BLIP 攻擊（需要 GPU）

```bash
$PY runtime/blip/tools/run_attack_cli.py \
  --source-image /path/to/source.png \
  --target-image /path/to/paired_target.png \
  --target-caption '目標英文描述' \
  --output /tmp/attackvlm_one_case
```

來源圖、目標圖與描述應依 `shared_inputs.zip` 的原始配對清單選取。輸出目錄必須不存在。工具依序執行 MF-ii、描述產生、MF-tt，並在輸出目錄保存 `commands.json`、每段日誌和圖片；不是重新訓練 BLIP。預設正式攻擊參數見 `runtime/blip/README_給網頁開發者.md`。

## 4. 單張 BLIP 防禦（需要 GPU）

```bash
$PY runtime/blip/tools/defend_cli.py \
  --image /path/to/input.png \
  --model models/blip/natural/deployment.joblib \
  --repaired-output /tmp/attackvlm_repaired
```

使用壓力情境部署模型時改傳 `models/blip/stress/deployment.joblib`。回傳 JSON 含四維特徵、風險、分流、原描述與最終描述。正式案例的五折重播須使用同情境、同一張圖的 `--scenario natural|stress --image-id ID`；工具按 `runtime/blip/artifacts/` 內對應測試 ID 選折。不能把五折重播模型拿去處理任意新圖。

原主機對自然情境正式攻擊圖 0028 使用留出折 4 的 GPU 單張防禦重跑：分流仍為 repair，生成的修復圖片 SHA-256、修復後描述與正式保存紀錄相同；風險分數略有差異。驗收腳本、原始輸入核對與未重算的指標見 [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md)。

## 5. 批次實驗腳本與結果

BLIP 的資料前處理、21 句描述與 CLIP 特徵腳本在 `scripts_original/formal_tests/paper_coco1000_v1/tcvad/experiment1_blip/scripts/`；五折訓練／評估在同目錄的 `evaluate_blip_rbf_svm_group5fold.py`，以及 `runtime/blip/tools/export_detector_models.py`。MF-ii／MF-tt 的正式來源另在 `scripts_original/work_code/`。

GIT、ViT-GPT2 的攻擊與 21 句描述、特徵、五折評估腳本原樣保存在 `scripts_original/formal_runs/{git,vitgpt2}/`，舊啟動腳本另在 `scripts_original/work_code/`，正式結果在 `results/{git,vitgpt2}/`。這些是原主機快照，部分仍有絕對路徑。五折模型是評估產物，另訓的部署 SVM 位於 `models/{git,vitgpt2}/{natural,stress}/`。

新寫的 GIT／ViT-GPT2 21 句描述入口接受明確的本機路徑；以下先檢查配對的 Clean／MF-tt 圖片 ID，通過後移除 `--inspect-only` 才會載入固定 revision 的描述模型並生成 JSON（需要相容 GPU 環境及第三方模型權重）：

```bash
$PY scripts/generate_cross_model_captions.py --model git \
  --clean-dir extracted/git/natural/clean/class0 \
  --attack-dir extracted/git/natural/mftt/class0 \
  --output-root /tmp/git_natural_new --count 1000 --inspect-only
```

ViT-GPT2 改用 `--model vitgpt2`、`extracted/vitgpt2/` 下的對應資料夾及另一個輸出根目錄。檢查模式不載入模型或寫入輸出。新入口採用舊腳本的 224×224、10 種旋轉、10 種縮放與四束確定性描述設定，依圖片 ID 儲存 42 句描述；GIT 與 ViT-GPT2 自然情境各一組在原主機 GPU 與舊程式及正式描述比對 42／42 相同，壓力情境各一組則先核對 ZIP 圖片 SHA-256，再與正式保存描述比對 42／42 相同，詳見 [GPU_SMOKE_AUDIT.md](GPU_SMOKE_AUDIT.md)。其餘圖片及完整修復流程仍待驗收，不能只憑單組入口宣稱全流程已可重現。

描述生成後，使用另一個可攜入口讀取合併 JSON，以 CLIP ViT-B/32 編碼文字並計算與原實驗同形狀的 `features_all`、`features_rotation`、`features_resize`。先以 `--inspect-only` 驗證 2,000 筆紀錄、1,000 組配對和 21 句順序，此模式不載入 GPU 套件或寫檔：

```bash
$PY scripts/extract_cross_model_features.py --model git \
  --captions /tmp/git_natural_new/captions/git_large_coco_21captions_1000pairs.json \
  --output-root /tmp/git_natural_new --count 1000 --inspect-only
```

移除 `--inspect-only` 後會載入 CLIP；如果離線環境已有本機 ViT-B/32 權重，可加 `--clip-checkpoint /path/to/ViT-B-32.pt`。正式輸出在 `--output-root/features/` 的 JSON、CSV 和摘要。ViT-GPT2 請改 `--model vitgpt2` 及相應輸入路徑。原主機 GPU 曾對各模型單組新描述重算特徵；GIT 單組對歷史保存值最大差約 `1.20e-05`。此外，使用四份正式**已保存描述**分別重編碼 1,000 組 Clean／MF-tt 配對後，GIT／ViT-GPT2 自然與壓力情境各 2,000 筆的特徵、同一部署 SVM 風險分數及分流，均與正式保存值逐值相同。完整表格與適用範圍見 [GPU_SMOKE_AUDIT.md](GPU_SMOKE_AUDIT.md)；這並未驗收全部圖片的描述重新推論或第二階段修復。

找回的 BLIP 12 組 SSS 原始執行順序、逐案輸入與結果檔名見 [SSS_SOURCES.md](SSS_SOURCES.md)。原始檔保存在 `scripts_original/` 並以 SHA-256 對照，正式校準中間結果另在 `results/blip/.../formal/calibration/`。在本目錄可執行 `python3 scripts/verify_sss_calibration.py`，不用 GPU 便能從保存的 4,200 筆逐案分數重算五折排名與 350 筆留出折結果；此指令不會重新生成影像、描述或 IQP。若 Windows 套用 patch 時更改了校準檔換行，在提交前執行 `python3 scripts/verify_sss_calibration.py --restore-original-newlines` 可在核對內容後還原封存的原始位元組。歷史 GPU 腳本仍有舊主機絕對路徑，在新機器不能直接當作圖像級重跑入口。

補充的 BLIP 單張中風險圖片級重跑命令與結果見 [BLIP_GPU_AUDIT.md](BLIP_GPU_AUDIT.md)；它只核對自然情境 0028 的一張攻擊圖，尚未重算全組修復成效。

## 6. GIT／ViT-GPT2 模型訓練與四維特徵計分（CPU）

交付目錄已含四個部署模型。若需重新匯出，指定新的輸出根目錄，以免覆蓋交付檔：

```bash
$PY scripts/train_deployment_svm.py --release-root . \
  --output-root /tmp/attackvlm_reexport_models
```

腳本核對四份正式特徵與評估設定後，分別訓練 2,000 筆全資料 SVM，並重新載入驗證。`scripts/score_detector_features.py` 使用各 VLM 產生的 21 句描述所擷取的四維特徵；下例的 `0.1` 只是介面測試值，不是實驗數據：

```bash
$PY scripts/score_detector_features.py \
  --model models/git/natural/deployment.joblib \
  --d-center 0.1 --d-iqr 0.1 --d-tail 0.1 --d-q95 0.1
```

ViT-GPT2 改傳 `models/vitgpt2/natural/deployment.joblib`。此單筆介面只接受已算好的四維特徵；新圖片的描述與特徵可依第 5 節兩支入口程式分別產生，原主機 GPU 驗收見 GPU 驗收紀錄。

GIT／ViT-GPT2 的新批次部署計分入口可以讀取上一節的完整特徵 JSON，核對模型旁的 manifest 與完整 SHA-256 後輸出逐筆風險及 low／medium／high 分流。新機器可先用 `--inspect-only` 在 CPU 驗證四個已存正式特徵檔，不會載入 joblib 或寫檔。以下是**新特徵上的部署推論**示例，不會執行第二階段修復，也不能用輸出計算舊五折 OOF 成績：

```bash
$PY scripts/score_cross_model_batch.py --model git --scenario natural \
  --features /tmp/git_natural_new/features/angular_features_1000pairs.json \
  --deployment-model models/git/natural/deployment.joblib \
  --output /tmp/git_natural_new/deployment_scores.json --count 1000 --inspect-only
```

通過後移除 `--inspect-only` 才計分。壓力情境改 `--scenario stress` 和對應部署模型；ViT-GPT2 改 `--model vitgpt2`。正式結果的五折分數只能使用配對留出折模型重播，部署模型是全 2,000 筆資料重訓，沒有獨立測試成績。網頁目前也只有 BLIP 的影像級單張防禦流程。

## 7. 網頁交接

現有網頁的 AttackVLM bridge 以 `ATTACKVLM_BUNDLE` 指向 BLIP runtime 根目錄，以 `ATTACKVLM_PYTHON` 指向 GPU Python，以 `ATTACKVLM_DEPLOYMENT_MODEL` 指向經確認的 BLIP 部署 joblib，並以 `ATTACKVLM_RESULTS` 指定輸出位置。設定或更換網站模型後仍需在實際 GPU 網頁上測試攻擊、防禦、圖片與 JSON 回傳。本目錄的 CPU 檢查只驗證模型檔可載入與計分，未代替端到端測試。
