# RADAR-Guard 整合網站

本目錄包含專題整合展示網站。網站以 Flask 提供 VLAttack 與 AttackVLM 頁面，讓使用者查看預先完成的案例，或在支援的 GPU 環境執行即時攻擊與防禦流程。

> **目前狀態：開發／移機驗收中。** 網站程式已改為從部署設定讀取外部環境路徑，`.env.example` 提供設定欄位。尚未完成乾淨環境安裝及別台 GPU 主機端到端驗收；部署主機需建立自己的 `.env` 才能啟動完整功能。

## 功能與頁面

| 頁面 | 用途 |
| --- | --- |
| `/` | 網站首頁與模組導覽 |
| `/vlattack-live` | VLAttack 即時流程：輸入圖片與問題，執行攻擊、TC-VAD 風險偵測，以及中風險的第二階段處置 |
| `/vlattack-cases` | 查看已整理的 VLAttack 案例及保存結果 |
| `/attackvlm` | AttackVLM 即時流程：以 BLIP 執行單張攻擊，再對原圖與攻擊圖進行風險判定及修復 |
| `/attackvlm-cases` | 查看 AttackVLM 預先完成的案例資料與保存結果 |
| `/results` | 結果頁面 |

網站中的案例展示會讀取既有圖片、描述、風險與防禦結果，不等同於重新執行完整實驗。即時推論則會呼叫模型及 GPU；不同頁面的可用功能和計算方式請參閱 [VLAttack 操作手冊](../VLAttack/文件/系統操作手冊.md) 及 [AttackVLM 操作手冊](../AttackVLM/MU.md)。

## 系統架構

- `app.py`：Flask 網站入口、頁面路由，以及 VLAttack API。
- `vlattack_engine.py`、`vlattack_live.py`：VLAttack 即時攻擊、特徵計算、風險判定與第二階段處置。
- `vlattack_bridge.py`：VLAttack 案例資料、描述產生與頁面 API。
- `attackvlm_bridge.py`、`defend_pair_cli.py`：AttackVLM 網頁工作佇列與 BLIP 命令列工具之間的橋接。
- `templates/`、`static/`：HTML 頁面、JavaScript 與樣式。
- `data/vlattack_demo/`：VLAttack 案例目錄與展示資料。

AttackVLM 網頁呼叫獨立的 Python 環境執行 GPU 工具；網站 Flask 環境與 AttackVLM 推論環境可以分開。網站目前只提供 BLIP 的影像級 AttackVLM 流程；GIT 與 ViT-GPT2 的功能範圍見 [AttackVLM README](../AttackVLM/README.md)。

## 環境需求

- Linux 為目前主要部署目標；即時攻擊與防禦需要相容的 NVIDIA GPU、CUDA、PyTorch 與模型權重。
- 網站 Python 環境需安裝 Flask、Pillow 等網站套件；VLAttack 推論環境與 AttackVLM 推論環境的版本不同，請分開管理。
- VLAttack 需要 BLIP 權重、MiniLM／BERT 模型及部署 SVM。BLIP 權重下載方式與放置位置見 [VLAttack README](../VLAttack/README.md)。
- AttackVLM 需要相容的 BLIP runtime、CLIP／BLIP 權重、部署 SVM、配對資料及圖片。資料取得和環境資訊見 [AttackVLM MU](../AttackVLM/MU.md)、[DATASETS.md](../AttackVLM/DATASETS.md) 與 [environment README](../AttackVLM/environment/README.md)。
- 上傳圖片大小上限為 20 MiB。

目前尚未提供經乾淨環境驗證的整合網站 `requirements.txt` 或 Conda 環境檔；VLAttack 和 AttackVLM 的套件清單不能直接視為網站整合環境的完整安裝檔。

## 設定

在啟動 Flask 前設定以下環境變數。路徑需改成部署機器上實際存在的位置；這些設定不應包含在公開的 `.env.example` 中的個人密碼或權杖。

### AttackVLM

| 變數 | 必要 | 說明 |
| --- | --- | --- |
| `ATTACKVLM_BUNDLE` | 是 | 含 `tools/run_attack_cli.py`、`tools/defend_cli.py` 的 BLIP runtime 根目錄 |
| `ATTACKVLM_PYTHON` | 是 | 可載入 AttackVLM 套件與 GPU 的 Python 執行檔 |
| `ATTACKVLM_RESULTS` | 是 | 網站工作輸出目錄；需可寫入 |
| `ATTACKVLM_DEPLOYMENT_MODEL` | 是 | BLIP 部署 SVM `.joblib` 檔案 |
| `ATTACKVLM_PAIRING_JSON` | 使用正式配對案例時 | 1,000 筆正式圖片配對 JSON；其中引用的 manifest、來源與目標圖片也必須存在 |
| `ATTACKVLM_CASES_JSON` | 使用防禦案例示範時 | 案例 key、情境、image ID 與圖片路徑的 JSON |

### VLAttack

| 變數 | 說明 |
| --- | --- |
| `VLATTACK_ROOT` | 含 VLAttack 的 `BLIP_attack/` 與相依程式的根目錄 |
| `VLATTACK_CHECKPOINTS_DIR` | BLIP `.pth` 權重所在目錄（若採用標準 `VLATTACK_ROOT` 結構，可由程式尋找） |
| `VLATTACK_DEVICE` | 推論裝置，通常設為 `cuda`；僅作 CPU 診斷時可設 `cpu` |
| `VLATTACK_SVM_MODEL` | 預留的部署模型設定；目前即時引擎仍從 `VLATTACK_STAGE1_CSV` 擬合 SVM，不會讀取此變數 |
| `VLATTACK_GPU_PYTHON` | 跨 Python 環境執行 VLAttack GPU worker 時使用的 Python；也可用舊名稱 `VLATTACK_PYTHON` |

完整設定範本見 [.env.example](.env.example)。網站程式也會讀取 `VLATTACK_CAPTION_PYTHON`、`VLATTACK_BLIP_ROOT`、`VLATTACK_BLIP_CHECKPOINT` 和 `VLATTACK_STAGE1_CSV`。實際模型檔案路徑、資料內容和 SVM 計分流程維持原設定；只將機器相關路徑改由環境變數指定。

## 啟動方式

### 老師主機目前的啟動方式

老師主機上的舊啟動腳本已把實際值寫在檔案內。修改程式時，先照下表把舊腳本的值搬到部署機器自己的 `.env`；不要把 `.env.example` 的空白值直接拿來啟動完整流程。設定完成後，在老師主機執行：

```bash
/workspace/Web/start_app.sh
```

若 `.env` 尚未建立，先複製範本：

```bash
cp /workspace/Web/.env.example /workspace/Web/.env
```

在 `.env` 填入該主機目前使用的路徑，再執行啟動指令。原有啟動設定對應如下：

| 設定 | 怎麼填 |
| --- | --- |
| `WEB_PYTHON` | 把舊 `start_app.sh` 最後啟動 Flask 的 Python 路徑填在這裡 |
| `ATTACKVLM_PAIRING_JSON`、`ATTACKVLM_BUNDLE`、`ATTACKVLM_PYTHON`、`ATTACKVLM_RESULTS`、`ATTACKVLM_DEPLOYMENT_MODEL` | 將舊 `start_app.sh` 中相同用途的 `export` 值搬到 `.env`，值保持原樣 |
| `VLATTACK_GPU_PYTHON` | 填原本 `app.py` 使用的 GPU Python 路徑；若和 `ATTACKVLM_PYTHON` 是同一個環境，可填相同值 |
| `VLATTACK_ROOT`、`VLATTACK_CHECKPOINTS_DIR`、`VLATTACK_STAGE1_CSV` | 填入主機上實際含 VLAttack 程式、checkpoint 與計分資料的路徑；若它們已在程式資料夾的預設相對位置，可省略個別覆寫值 |

啟動腳本會依自身位置找到網站目錄、載入 `.env`，再啟動 Flask。各機器的路徑只放在該機器未提交的 `.env`，其他電腦填自己的路徑。啟動後依主機的連線方式開啟網站。

### 在其他機器啟動

其他機器先複製 `.env.example` 為 `.env` 並填入該機器的設定，確認模型、資料、GPU Python 和 Flask 環境都已安裝，再執行 `./start_app.sh`。直接執行 `python app.py` 時，需先在 shell 匯出相同環境變數；Python 程式不會自行載入 `.env`：

```bash
cd RADAR-Guard/Web
export ATTACKVLM_BUNDLE=/path/to/attackvlm/runtime/blip
export ATTACKVLM_PYTHON=/path/to/attackvlm-python
export ATTACKVLM_DEPLOYMENT_MODEL=/path/to/models/blip/natural/deployment.joblib
export ATTACKVLM_RESULTS=/path/to/writable/attackvlm-results
export VLATTACK_ROOT=/path/to/VLAttack
export VLATTACK_CHECKPOINTS_DIR=/path/to/blip/checkpoints
export VLATTACK_DEVICE=cuda
python app.py
```

若要使用 AttackVLM 正式配對案例或防禦案例頁面，還需設定 `ATTACKVLM_PAIRING_JSON`、`ATTACKVLM_CASES_JSON` 及其引用的資料檔案。repo 尚未提供經乾淨環境驗證的整合環境檔。

## 常見問題

- **頁面能開，但即時攻擊失敗：**確認 GPU Python 可執行、CUDA 可用、模型權重存在，並查看工作輸出目錄的 `runner.log`。
- **AttackVLM 回報缺少 server setting：**檢查 `ATTACKVLM_BUNDLE`、`ATTACKVLM_PYTHON`、`ATTACKVLM_RESULTS` 與所選功能需要的模型／資料變數。
- **VLAttack 找不到模型或程式：**確認 `VLATTACK_ROOT` 指向正確專案根目錄，並確認 checkpoints、MiniLM／BERT 權重及 SVM 檔案可讀取。
- **案例圖片或結果無法顯示：**案例 JSON、catalog、圖片路徑必須與該部署環境一致；正式配對資料會核對 manifest 雜湊。
- **從瀏覽器上傳失敗：**確認圖片格式為 PNG、JPG、JPEG 或 WebP，且檔案小於 20 MiB。

## 已知限制與驗收狀態

- 部署用 `.env` 必須由各主機自行建立；repo 只提供 `.env.example`，不保存主機路徑或私密設定。
- 根目錄以外的實驗原始快照仍可能保留歷史主機路徑；執行前請使用整合網站提供的可攜入口與設定。
- 整合網站乾淨環境安裝紀錄尚未完成。
- [端到端驗收表](../../docs/E2E_TEST.md) 已建立，GPU 主機實測結果、截圖、耗時與 GPU 用量尚未填入。
- 預先完成的展示案例可用來解說流程，但不能當作新圖片的即時推論，也不能取代完整實驗重跑。

## 相關文件

- [根目錄專案說明](../../README.md)
- [VLAttack 操作手冊](../VLAttack/文件/系統操作手冊.md)
- [VLAttack 實驗說明](../VLAttack/README.md)
- [AttackVLM 操作手冊](../AttackVLM/MU.md)
- [AttackVLM 系統設計](../AttackVLM/SDS_AttackVLM.md)
- [AttackVLM 資料集說明](../AttackVLM/DATASETS.md)
- [第三方授權與資料集條款](../../THIRD_PARTY_LICENSES.md)
