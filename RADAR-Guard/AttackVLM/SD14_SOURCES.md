# AttackVLM 目標圖生成來源（COCO1000）

正式生成器與啟動腳本原樣保存在 `scripts_original/formal_tests/paper_coco1000_v1/scripts/`：`txt2img_coco_per_prompt_seed.py` 和 `run_sd14_target_1000_resume.sh`。原先的五張試跑腳本、兩份位元組相同的官方 `txt2img_coco.py` 快照也在 `scripts_original/`。五支腳本的來源 SHA-256 見 `scripts_original/sd14_recovered_sources_sha256.json`；正式資料在 `results/blip/formal_tests/paper_coco1000_v1/target_generation/`，逐檔雜湊及原封存檔資訊見該目錄的 `source_provenance.json`。

## 正式設定與配對

| 項目 | 當時設定與來源 |
| --- | --- |
| Prompt | `captions/target_captions_1000.txt` 共 1,000 行；逐筆等於 `manifests/coco1000_attack_manifest.json` 的 `samples[].target_caption`。manifest 保留來源 COCO image ID、目標描述 annotation ID 與來源 image ID。 |
| 模型 | Stable Diffusion v1.4；原主機 checkpoint `sd-v1-4-full-ema.ckpt`、設定 `v1-inference.yaml`。第三方 checkpoint 不包含在本交付。 |
| 取樣 | PLMS、50 steps、eta=0、guidance scale=7.5、512×512、每句 1 張、autocast；原始腳本還套用安全檢查與浮水印。 |
| Seed | 從 2024 到 3023；生成器每張取樣前執行 `seed_everything(base_seed + index)`。正式執行日誌含 1,000 筆連續的 index／seed。 |
| 輸出 | raw `samples/00000.png`～`00999.png` 對應 paired `class0/0001.png`～`1000.png`；`formal1000/sd14_target_1000_pairing.json` 記錄各張 SHA-256。原主機另逐張比較 raw 與 paired 的雜湊，1,000/1,000 相同。 |

正式日誌以 gzip 存在 `target_generation/logs/sd14_target_1000_fixed_pythonpath_20260812_003104.log.gz`。日誌顯示從既有 0 張開始、最後有 1,000 張 512×512 RGB 圖，並輸出 `SD14_TARGET_1000_VALIDATION_OK`。壓縮只為方便版本控管；`source_provenance.json` 同時保留未壓縮日誌 SHA-256。正式配對 JSON 的 `manifest_sha256` 也與交付 manifest 原始位元組雜湊一致。

## CPU 驗算

在 AttackVLM 目錄執行：

```bash
python3 scripts/verify_sd14_targets.py
```

程式核對五支腳本來源、正式 manifest、1,000 行 prompt、配對 JSON、日誌的 1,000 筆 seed、設定與逐筆檔名。若已解壓 `shared_inputs.zip`，可以追加 `--paired-dir extracted/shared/paired_target_images/class0`，逐張比對 1,000 張圖片與配對 JSON 所存 SHA-256（此路徑以操作手冊中的解壓目錄為例）。只有提供此參數時才會重新讀取圖片。2026-12-06 在 Windows clone 執行此項檢查，回傳 `paired image SHA-256 checked: 1000`。

此驗算確認保存的紀錄互相一致。原始生成腳本仍使用舊主機的 SD 原始碼、checkpoint 與絕對路徑；尚無全新 GPU 環境從頭重新生成並逐像素驗收的紀錄。不同 GPU／套件版本也可能產生不同位元組，因此不能將 CPU 紀錄驗算當成重新生成的證明。
