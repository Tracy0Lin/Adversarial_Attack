# AttackVLM 報告數字與原始結果對照

本頁只整理 AttackVLM 圖片描述分支。從 repo 根目錄執行：

```bash
python3 RADAR-Guard/AttackVLM/scripts/verify_reported_numbers.py
```

此指令只讀已保存的 JSON，核對關鍵數字與分流筆數；不需要 GPU，也不會重新產生攻擊圖、描述或 SVM 預測。報告表號若有重新編排，應以表題與下表的資料欄位對照。

| 報告內容 | 已保存的資料檔（相對於本目錄） | 欄位／計算 |
| --- | --- | --- |
| BLIP 自然情境：57.2% → 2.2% 與分流 | `results/blip/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/formal/final_pipeline/results/radar_vlm_final_pipeline_summary.json` | `summary.cascade_security`：572 → 22/1,000；`summary.risk_routing`；注意 `stage1_plus_stage2.FN=36` 與最終目標達標 22 張的判定口徑不同 |
| BLIP 平衡式壓力測試：100% → 2.8%，三策略消融 | `results/blip/formal_tests/attackvlm_three_scenarios_v1/blip/experiment2_stress/tcvad/final_pipeline/formal/final_pipeline/results/radar_vlm_final_pipeline_summary.json` | `summary.cascade_security`：1,000 → 28；`summary.stage1_only`、`stage2_alone_operational`、`stage1_plus_stage2` |
| BLIP 自然／壓力第一階段 AUROC | `runtime/blip/reference_data/project/formal_tests/paper_coco1000_v1/tcvad/experiment1_blip/results/blip_rbf_svm_group5fold_oof_metrics.json`；`runtime/blip/reference_data/project/formal_tests/attackvlm_three_scenarios_v1/blip/experiment2_stress/tcvad/stage1/results/blip_rbf_svm_group5fold_oof_metrics.json` | `overall_oof_metrics.roc_auc`：0.9813525／0.989941 |
| BLIP 12 組 SSS 選參及五折比較 | `results/blip/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/formal/calibration/results/sss_formal_medium350_{complete_per_record,fold_rankings,oof_selected_records}.csv`、`sss_formal_medium350_{complete,12configs_summary}.json` | `python3 scripts/verify_sss_calibration.py` 重新計算五折訓練側 12 組 SSS 排名與 350 筆留出折；平均 SSS=0.8762、五折皆選 `bilateral_strong`。五個訓練折平均 ASR=55.90%→6.34%，留出折 ASR=55.91%→6.36%；兩者口徑不同 |
| ViT-GPT2 自然情境：51.6% → 3.8%，分流 | `results/vitgpt2/natural/sss_bilateral_strong/results.json` | `full_pipeline.raw_target_success_before/after`：516 → 38；`routing` |
| ViT-GPT2 壓力測試：100% → 6.4%，分流 | `results/vitgpt2/stress/tcvad/stage2_medium/results.json` | `summary`：High 682、Medium 修復後殘留 46、Low 通過 18，合計 64；`summary.risk_routing` |
| ViT-GPT2 壓力測試乾淨圖 6.1% 受影響、完整流程 93.75% | 同上 `medium_records` 加上壓力分流結果 | 130 張 Medium Clean 中，修復前後描述相似度 ≥0.80 的有 79 張；另外 10 張 High 被阻擋，故 FP=51+10=61、TN=860+79=939、(936+939)/2,000=93.75%。此為**事後補充統計**，不是原檔內直接列出的完整矩陣 |
| ViT-GPT2 自然／壓力第一階段 AUROC | `results/vitgpt2/natural/defense/svm_group5fold/results.json`；`results/vitgpt2/stress/tcvad/stage1/svm_group5fold/results.json` | `oof.roc_auc`：0.978021／0.982082 |
| GIT 自然情境：14.6% → 1.1%，分流 | `results/git/natural/sss_bilateral_strong/results.json` | `full_pipeline.raw_target_success_before/after`：146 → 11；`routing` |
| GIT 壓力測試：100% → 6.9%，乾淨圖 9.1% 受影響 | `results/git/stress/tcvad/final_pipeline/results/git_experiment2_final_pipeline_summary.json` | `summary.attack_outcome`：1,000 → 69；`summary.clean_outcome`：11 張 High 阻擋＋80 張 Medium 未達描述保留門檻，FP=91；`summary.full_pipeline`：Accuracy=92% |
| GIT 自然／壓力第一階段 AUROC | `results/git/natural/defense/svm_group5fold/results.json`；`results/git/stress/tcvad/stage1/svm_group5fold/results.json` | `oof.roc_auc`：0.7753145／0.906096 |
| 純攻擊測試 | GIT：`results/git/attack_only/results/git_experiment3_attack_only_summary.json`；ViT-GPT2：`results/vitgpt2/attack_only/tcvad/full_pipeline/results/vitgpt2_experiment3_summary.json`；BLIP：沿用上述壓力測試攻擊側 | 不含 Clean；使用平衡式壓力測試同一批成功攻擊及處理結果，三模型最終 ASR 分別為 BLIP 2.8%、ViT-GPT2 6.4%、GIT 6.9%，**不是三組獨立抽樣** |

## 情境名稱與判定口徑

- 程式與資料夾的 `natural` 是報告的「自然情境」：1,000 張一般 MF-tt 輸出與 1,000 張配對 Clean；攻擊圖不要求一開始全部成功。
- `stress` 是「平衡式壓力測試」：1,000 張已確認成功攻擊與 1,000 張配對 Clean。只保留這 1,000 張攻擊的「純攻擊測試」沿用相同分數、資料與處理結果。
- AUROC 來自正負類各 1,000 張的第一階段五折 OOF 分數；純攻擊只有正類，沒有可計算的 AUROC。
- BLIP 以修復後／前 CIDEr 比值低於 0.30 判定嚴重損傷；ViT-GPT2 補充統計與 GIT 壓力測試以修復前後描述的 CLIP 相似度低於 0.80 判定未保留。跨模型良性誤判率並非完全相同的品質定義。
- BLIP 的三策略正式消融只在壓力測試做過；ViT-GPT2、GIT **沒有僅第二階段對所有輸入處理的正式結果**。不能把第一階段二元分類的 FN／FP 或完整流程結果假裝成三策略消融。
- 這些報告數字是五折 OOF 與當時固定樣本的結果，不能當成 `deployment.joblib` 在獨立新資料上的成績。
