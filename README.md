# Adversarial_Attack

本 repository 收錄 RADAR-Guard 專題的兩條攻擊實驗線與網站程式。目前以各分支文件說明可重建範圍；整合網站與完整資源下載入口仍須依老師的補強清單整理，根目錄舊版 `Web/` 尚不能當作最終整合網站。

## AttackVLM（廖敏涵）

- [AttackVLM 交付與操作入口](RADAR-Guard/AttackVLM/README.md)
- [報告數字 → 結果檔 → CPU 驗算](RADAR-Guard/AttackVLM/REPORT_SOURCES.md)：執行 `python3 RADAR-Guard/AttackVLM/scripts/verify_reported_numbers.py`。
- 程式的 `natural` 對應自然情境；`stress` 對應平衡式壓力測試；純攻擊沿用壓力測試的 1,000 張攻擊側結果，並非獨立抽樣。
- 單張影像的攻擊與防禦命令列目前只有 BLIP。GIT 與 ViT-GPT2 交付正式腳本、結果與四維特徵層級的 SVM 計分；網站尚未接入兩者的圖片流程。

## 其他交付

- [VLAttack 分支](RADAR-Guard/VLAttack/README.md)
- `Web/`、`Web拷貝/` 為先前網站程式；整合版應由負責網站的組員從實際運行主機匯入後另行驗收。
