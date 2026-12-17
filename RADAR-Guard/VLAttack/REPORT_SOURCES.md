# VLAttack 報告數字與原始結果對照

本頁整理 VLAttack 分支的報告數字出自哪個資料檔、由哪支腳本算出。**報告的數字為準**；repo 重算結果與報告不同的地方，列在文末「與報告的差異」，沒有更正報告。

從 repo 根目錄執行 CPU 驗算（不需要 GPU、權重或圖片）：

```bash
python RADAR-Guard/VLAttack/重算工具/reproduction_audit/verify_reported_numbers.py
```

結果寫入 `重算工具/reproduction_audit/reproduction_audit.json`，說明見該資料夾的 README。下表路徑均相對於 `RADAR-Guard/VLAttack/`。

> 報告表號：報告檔不在本 repo，表號與表題的逐一對應【待報告負責人補】。目前只確定：表 4.28 為 C1～C4；表 4.15、4.17、4.19、4.22、4.24 與三個實驗的端到端 ASR 有關。

| 報告內容 | 資料檔 | 計算腳本 |
| --- | --- | --- |
| 攻擊成效：Exp1 初始 ASR 46.1%（461/1000，計分表 `fooled_before`） | `實驗/資料/BLIP/主流程_multi_captioner/exp1_blip/sigma08_fixed/rows_scored.csv` | `實驗/程式/3_評估/analyze.py` |
| 攻擊紀錄：Exp1 462/1000、SSIM 0.8003 | `實驗/資料/BLIP/舊流程/exp1_mixed1000/` | `實驗/程式/1_攻擊與資料建立/` |
| Stage 1 正式 11/22：Exp1、Exp2 的 cosine／角距四維 AUROC、Recall、Precision、F1 | `實驗/資料/BLIP/Stage1正式_11-22/`（`formal_1122_rpf1.csv`、`oof_scores.csv`、`bootstrap_delta.csv`） | `實驗/程式/3_評估/run_rotation_cos_vs_ang.py`、`compute_rpf1.py` |
| Stage 1 風險分流（逐列風險分數與低／中／高） | `實驗/資料/BLIP/舊流程/*/tcvad_stage1_4_academic_dataset.csv` | `實驗/程式/2_訓練/train_stage1_svm.py` |
| Stage 2：SSS σ\* = 0.8、翻轉偵測 σ_det = 1.5 | `實驗/資料/BLIP/舊流程/exp2_success1000/`（`sss_per_theta_raw.csv`、`sss_best_theta.json`）、`舊流程/steps100_alpha0.002_run1000/`（`theta_det.json`、`theta_det_sweep.csv`） | `實驗/程式/3_評估/`（`sss_denoise.py`、`evaluate_stage2_gaussian.py`、`answer_flip_detector.py`） |
| 端到端 ASR：Exp1 46.1% → 24.0%（相對下降 47.94%） | `實驗/資料/BLIP/主流程_multi_captioner/exp1_blip/sigma08_fixed/rows_scored.csv`、`pipeline_variants.csv` | `實驗/程式/3_評估/analyze.py`、`run_analyze_sigma08.py` |
| 端到端 ASR：Exp2 100% → 40.9% | `實驗/資料/BLIP/舊流程/exp2_success1000/`（`tcvad_stage1_4_academic_dataset.csv`、`sss_per_theta_raw.csv`） | `實驗/程式/3_評估/evaluate_best_stage1_new.py` |
| 端到端 ASR：Exp3 100% → 35.9% | `實驗/資料/BLIP/主流程_multi_captioner/exp3_blip/sigma08_fixed/rows_scored.csv`、`pipeline_variants.csv` | 同 Exp1 |
| Florence-2 三個實驗（報告用） | `實驗/資料/Florence/florence_vlattack/exp{1,2,3}/florence2/vqa_florence2_sigma08_fixed/` | `實驗/程式/Florence/評估/` |
| 另一組 Florence 研究（白盒 PGD） | `實驗/資料/Florence/florence_victim/` | `實驗/程式/Florence/攻擊/florence_victim/` |
| 表 4.28：C1～C4／C1～C7 分流 | `實驗/資料/分流分析_C1到C7/` | `實驗/程式/4_報告產生/stage_routing_deep_dive/build_report.py`、`重算工具/recompute_c1c4.py` |
| 題目難度與 C1～C7 | `實驗/資料/題目難度/`（`labels.csv`、`c1c7_by_difficulty.csv`） | `實驗/程式/5_題目難度/`、`4_報告產生/regen_c1c7_by_difficulty.py`（還原版） |
| 部署模型 | `實驗/模型/`（三個 `.joblib`、`model_metadata.json`） | `實驗/程式/2_訓練/train_stage1_svm.py` |

## 與簡報、報告的差異

| 項目 | 簡報／報告 | repo 採用（計分表重算） | 說明 |
| --- | --- | --- | --- |
| Exp1 防禦後 ASR | 24.1% | 24.0%（240/1000） | 差 0.1 個百分點，repo 已改用 24.0% |
| Exp3 防禦後 ASR | 36.0% | 35.9%（359/1000） | 差 0.1 個百分點，repo 已改用 35.9% |
| Exp2 防禦後 ASR | 40.9% | 主流程重算為 39.5% | 40.9% 出自 `舊流程/exp2_success1000` 的流程：依題號分組三折。Exp1、Exp3 出自 `主流程_multi_captioner`：依照片分組五折。三個實驗的流程不同。同一套主流程（依照片分組五折）算出的 Exp2 為 39.5% |
| BLIP 預設 θ 的 Exp1、Exp2 計分表 | — | 分別有 3 張、2 張乾淨圖的 `fooled_before` 為 `True` | 推測是較早版本產生，修正前後所有統計相同 |

| BLIP 只做濾波（僅第二階段）ASR、準確率 | 53.9%、70.50% | 54.1%（541/1000）、70.40% | 簡報數字在 repo 找不到出處；repo 採主流程 `exp2_blip/sigma08_fixed/pipeline_variants.csv` 的 `A2b_stage2_mitigate_only` |

前兩列與第五列 repo 已改用計分表數字，`verify_reported_numbers.py` 只剩最後一列的 2 項「不一致」，詳見 `重算工具/reproduction_audit/README.md`。
