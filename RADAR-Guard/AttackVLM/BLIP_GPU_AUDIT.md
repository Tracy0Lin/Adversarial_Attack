# BLIP 中風險修復單張 GPU 驗收（2026-12-07）

本頁只記錄 **BLIP 自然情境、MF-tt 影像 0028** 的圖片級防禦重跑。使用原實驗主機的 GPU、原有 Python 環境與 `runtime/blip/tools/defend_cli.py`，指定 `--scenario natural --image-id 0028`，使第一階段按正式配對 ID 使用留出折 4 的模型。稽核腳本為 [`scripts/audits/blip_medium_repair_smoke_20261207.py`](scripts/audits/blip_medium_repair_smoke_20261207.py)；單次執行的逐項證據在 [`results/blip_medium_repair_smoke_audit_20261207.json`](results/blip_medium_repair_smoke_audit_20261207.json)。

稽核先對照 `data/blip_dataset.zip` 內的 `natural/mftt/class0/0028.png` 與正式來源圖片 SHA-256；確認此圖在正式 OOF 紀錄屬 fold 4、Medium，並核對留出折名單。校準圖像 manifest、描述 JSON 和正式分流摘要由原實驗目錄讀取；三者先分別核對腳本內固定的完整 SHA-256。交付目錄中如有同位元組檔案也可使用。輸出只寫入另設的工作目錄，不覆蓋正式結果。

| 核對項目 | 結果 |
| --- | --- |
| 正式／重跑第一階段風險分數 | `0.7056674166739859`／`0.7054554075996826`；絕對差 `0.00021200907430329874` |
| 重跑分流 | `repair`，仍為中風險 |
| 修復設定 | `bilateral_strong`：直徑 7、sigma_color 50、sigma_space 7；與保存的設定相同 |
| 新生成修復圖片與正式 manifest | SHA-256 完全相同 |
| 新生成修復描述與正式保存的 base 描述 | 逐字相同 |

在原主機用同一套 GPU 環境執行：

```bash
/workspace/projects/couser/environments/attackvlm/bin/python -u \
  /path/to/AttackVLM/scripts/audits/blip_medium_repair_smoke_20261207.py \
  --release-root /path/to/AttackVLM \
  --original-root /workspace/projects/couser/AttackVLM_Official_Reproduction \
  --work-root /path/to/new-temporary-output
```

`--inspect-only` 可先核對來源、圖片、模型折數和雜湊，不載入 BLIP；正式執行會在工作目錄產生 `blip_medium_repair_smoke_audit.json`。原主機此次使用的交付目錄是 `/workspace/projects/couser/RADAR_Guard_GitHub_Staging_20261125/upload_ready/AttackVLM`，結果標記 `ATTACKVLM_BLIP_MEDIUM_REPAIR_IMAGE_AND_CAPTION_EXACT`。

本次驗證的範圍是**一張已保存的攻擊圖片進入防禦後，經中風險分流、雙邊濾波與 BLIP 描述**。JSON 中正式結果的攻擊成功前／修復後欄位只供對照，本次**沒有重新計算目標相似度、ASR、IQP、SP 或 CIDEr**。也沒有重新產生 MF-ii／MF-tt 攻擊、重跑其餘 349 筆 Medium 校準案例、驗收全新 GPU 環境或網站流程；不能用單張一致性取代整體成效。十二組設定和 350 筆留出折的保存數值重算另見 [SSS_SOURCES.md](SSS_SOURCES.md)。
