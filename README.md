# RADAR-Guard：多模態對抗攻擊與雙階段防禦

> **草稿（2026-12-06）**：標示【待補】的欄位要等對應項目完成或由負責人確認後再填。

RADAR-Guard 是畢業專題的成果 repo。專題以兩條攻擊線檢驗視覺語言模型（VLM）的弱點，再用同一套雙階段防禦處理：

- **第一階段（TC-VAD）**：把影像旋轉 ±5° 後重新產生描述，比較描述之間的語意角距離，再用 SVM 判斷風險高低。
- **第二階段（SSS）**：中風險影像經高斯濾波修復，並用答案翻轉偵測確認處置。

| 攻擊線 | 方法 | 受測模型 | 負責人 | 分支文件 |
| --- | --- | --- | --- | --- |
| VLAttack | 視覺模態黑盒遷移攻擊（BSA PGD） | BLIP-VQA；Florence-2 為跨模型驗證 | 林明玉 | [RADAR-Guard/VLAttack/README.md](RADAR-Guard/VLAttack/README.md) |
| AttackVLM | 白盒語意扭曲 | BLIP；GIT-large-COCO、ViT-GPT2 為跨模型驗證 | 廖敏涵 | [RADAR-Guard/AttackVLM/README.md](RADAR-Guard/AttackVLM/README.md) |
| 整合網站 | 兩條攻擊線的上傳、風險分流與處置介面 | — | 羅翊瑄 | `RADAR-Guard/Web/`（見「已知問題」） |

## 目錄地圖

```text
.
├── README.md                         # 本文件
├── RADAR-Guard/
│   ├── VLAttack/                     # 正式交付：VLAttack 系統、實驗程式、資料、模型、驗證工具
│   └── AttackVLM/                    # 正式交付：AttackVLM 三個模型的程式、資料、模型、結果
│   └── Web/                          # 整合網站（Flask）：VLAttack 與 AttackVLM 兩條線的上傳、分流與處置
└── RADAR-Guard_GitHub補強修正清單.md   # 補強工作清單
```

`RADAR-Guard/` 底下三個資料夾為正式交付。整合網站 `Web/` 由羅翊瑄從實驗主機匯入，是否與報告第五章一致尚待驗收（B6）。

## 可重建程度

| 目標 | 狀態 | 說明 |
| --- | --- | --- |
| 以 CPU 驗算報告數字 | 可以 | 兩條攻擊線各有驗算腳本，不需要 GPU、權重或圖片。見「快速開始 A」 |
| VLAttack 單獨網頁 | 部分 | 程式、SVM 與 7 個展示案例齊全，需自行下載 BLIP 權重；`requirements.txt` 已在 Linux 全新 Python 3.10 環境安裝成功（見「A-3」），網頁本身的 GPU 推論尚未在乾淨機器驗收 |
| AttackVLM 單張攻擊與防禦 | 部分 | 只有 BLIP 的命令列工具，需要 GPU 與 LAVIS 環境；GIT、ViT-GPT2 只有四維特徵層級的計分 |
| 報告第五章的整合平台 | 部分 | 網站程式已在 `RADAR-Guard/Web/`，固定主機路徑已改由 `.env` 設定；尚未在別台機器驗收 |
| 從頭重跑全部實驗 | 不可以 | 缺少的程式與資料見「已知問題」 |

## 環境

三套環境各自獨立，請分開建立。

| 用途 | Python | 主要套件 | 環境檔 |
| --- | --- | --- | --- |
| 驗算報告數字（VLAttack） | 3.10 或 3.11 | scikit-learn 1.6.1、numpy **1.24.4**（1.25 以上在 AVX-512 CPU 上五折分法會變）、pandas 2.3.3、joblib 1.6.0 | [requirements.txt](RADAR-Guard/VLAttack/requirements.txt) |
| VLAttack 網頁與推論 | 3.10.11 | PyTorch 2.2.2、scikit-learn 1.6.1 | [requirements.txt](RADAR-Guard/VLAttack/requirements.txt) |
| VLAttack 實驗 | 3.10.11 | PyTorch 1.13.1、scikit-learn 1.7.2 | [requirements_experiment.txt](RADAR-Guard/VLAttack/requirements_experiment.txt)、[environment.yaml](RADAR-Guard/VLAttack/environment.yaml) |
| AttackVLM | 3.9 | PyTorch 2.5.1+cu121、LAVIS 1.0.2 | 【待補】目前只有環境清點檔 `runtime/blip/environment/requirements.reference.txt`，尚不能一鍵安裝 |

## 外部資源

程式碼、結果表與 SVM 模型在 repo 內；權重、公開資料集與大型圖片檔不在 Git 內。

- **下載腳本**：【待補】`tools/fetch_assets.py` 尚未加入 repo（A6）。完成後，在此說明 `--list`、`--group`、`--verify` 的用法。
- **BLIP 權重**（Salesforce 官方，不需申請）：下載網址與 SHA-256 見 [VLAttack README](RADAR-Guard/VLAttack/README.md) 的「BLIP 預訓練權重」。放在 `BLIP_attack/checkpoints/`，或設定環境變數 `VLATTACK_CHECKPOINTS_DIR`。
- **Hugging Face 模型**：`all-MiniLM-L6-v2`、`bert-base-uncased`、Florence-2、GIT、ViT-GPT2 在首次執行時自動下載。MiniLM 與 Florence-2 已固定為實驗當時的 revision，可用 `MINILM_REVISION`、`FLORENCE_LARGE_REVISION`、`FLORENCE_LARGE_FT_REVISION` 覆蓋。
- **Stable Diffusion v1.4**：只有重新產生目標影像時才需要，且需先在 Hugging Face 同意授權（目前缺少產生程式，見「已知問題」）。
- **公開資料集**：COCO、VQAv2 請從官方網站下載並遵守其使用條款。VQAv2 標註網址為 `https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip`。
- **實驗圖片（私有 Release）**：本 repo 為私有。取得存取權、安裝 [GitHub CLI](https://cli.github.com) 並執行 `gh auth login` 後：

  ```bash
  gh release download vlattack-data-v1 --repo Tracy0Lin/Adversarial_Attack --dir release_zips_download
  ```

  Release `vlattack-data-v1` 已有 VLAttack 的 11 個 zip（雜湊見 `RADAR-Guard/VLAttack/實驗/資料/release_zips/SHA256SUMS.txt`），以及原本就在的 AttackVLM 4 個資料 zip。AttackVLM 的資料目前文件仍寫 Git LFS，是否改由 Release 下載待廖敏涵確認（A5）。

放置路徑：腳本的預設值為 `external_assets/`，也可以用各腳本的環境變數指定。

## 快速開始

### A. 以 CPU 驗算報告數字（不需要 GPU）

```bash
git clone https://github.com/Tracy0Lin/Adversarial_Attack.git
cd Adversarial_Attack

# VLAttack：406 項檢查，結果寫入 reproduction_audit.json
python RADAR-Guard/VLAttack/重算工具/reproduction_audit/verify_reported_numbers.py

# AttackVLM：三個模型的自然／壓力情境
python3 RADAR-Guard/AttackVLM/scripts/verify_reported_numbers.py
```

VLAttack 驗證結果（2026-12-17）：406 項中 401 項相符、2 項不一致、3 項略過，說明見 [reproduction_audit/README.md](RADAR-Guard/VLAttack/重算工具/reproduction_audit/README.md)。AttackVLM 套件需求請見 [MU.md](RADAR-Guard/AttackVLM/MU.md)。

repo 放在很深的資料夾時（完整路徑超過 260 字元），Windows 上 Python 會讀不到部分檔案。請放在較短的路徑，或開啟 Windows 長路徑支援。

#### A-1. 用 `environment.yaml` 建立環境（Linux／Windows，B3）

`RADAR-Guard/VLAttack/environment.yaml` 原本是 Linux 上 `conda env export` 的結果，裡面有 Linux 專用的建置字串（如 `=h06a4308_0`）與 `libgcc-ng`、`libstdcxx-ng`、`ncurses` 等套件，在 Windows 上會出現 `PackagesNotFoundError`。現已改成跨平台版本：拿掉建置字串與 Linux 專用套件，只有 Linux 能裝的 `nvidia-*`、`triton` 加上 `sys_platform == "linux"`；PyPI 沒有 Windows wheel 的 `tensorboard-data-server` 改由 conda-forge 安裝；`tensorflow-io-gcs-filesystem` 在 Windows 改用 0.31.0；`fasttext` 改用有 wheel 的 `fasttext-wheel` 0.9.2（同一版本）。

```bash
git clone https://github.com/Tracy0Lin/Adversarial_Attack.git
cd Adversarial_Attack
conda env create -f RADAR-Guard/VLAttack/environment.yaml
conda activate VLAttack
```

Windows 請在 Anaconda Prompt 執行相同指令，並把 repo 放在較短的路徑。

這個環境是 Python 3.8、scikit-learn 1.3.0，與當初的實驗環境相同，但**不是**驗算報告數字用的環境：直接在這個環境跑 `verify_reported_numbers.py`，載入 `.joblib` 時會因 sklearn 版本不同而出現 1 項 ERROR（結果 385 PASS、2 不一致、3 略過、1 錯誤）。驗算請用下面的環境。

#### A-2. 驗算環境（Python 3.10，scikit-learn 1.6.1）

```bash
conda create -n radar_verify python=3.10 -y
conda activate radar_verify
pip install scikit-learn==1.6.1 numpy==1.24.4 pandas==2.3.3 joblib==1.6.0
python RADAR-Guard/VLAttack/重算工具/reproduction_audit/verify_reported_numbers.py
```

**注意 numpy 版本：** 驗算腳本用 `GroupKFold(n_splits=5)` 依照片分折，同大小的照片群組之間的順序由 `numpy.argsort` 的預設排序決定。numpy 1.25 起，在支援 AVX-512 的 CPU 上這個排序的平手順序會改變，分折結果就不同。numpy 1.24.4（或 1.24.3）在任何 CPU 上都得到 **406 項中 401 項相符、2 項不一致、3 項略過**；numpy 1.25 以上在有 AVX-512 的機器得到 337 項相符、66 項不一致（沒有 AVX-512 的機器仍是 401 項）。2026-12-17 的三次 CI 因此失敗；CI 已改為固定 `numpy==1.24.4`（commit `46bfeb4`），之後恢復通過。

乾淨安裝測試（2026-12-17，Linux x86_64，全新 clone，conda 26.9.4）：

| 環境 | 結果 |
| --- | --- |
| `conda env create -f RADAR-Guard/VLAttack/environment.yaml`（Python 3.8.20、sklearn 1.3.0） | 安裝成功；驗算 385 PASS、2 不一致、3 略過、1 錯誤（sklearn 版本不同） |
| Python 3.10、scikit-learn 1.6.1、numpy 1.26.4、pandas 2.3.3、joblib 1.6.0（與 CI 相同） | 337 PASS、66 不一致、3 略過 |
| Python 3.10、scikit-learn 1.6.1、numpy 1.24.4、pandas 2.3.3、joblib 1.6.0 | **401 PASS、2 不一致、3 略過、0 錯誤** |

2 項不一致是已知的 BLIP 預設 θ 計分表 `fooled_before` 旗標問題。Windows 實測（2026-12-18）：GitHub Actions `windows-latest`（windows-2025-vs2026，conda 26.10.0）以 `conda env create -f RADAR-Guard/VLAttack/environment.yaml` 從零安裝成功，job 共 4 分 39 秒：[verify-windows-env run 50142667829](https://github.com/Tracy0Lin/Adversarial_Attack/actions/runs/50142667829)。安裝後 Python 3.8.20，`numpy` 1.24.4、`pandas` 2.0.3、`sklearn` 1.3.0、`torch` 2.4.1+cpu、`transformers` 4.15.0、`timm` 0.4.12、`fasttext`、`tensorflow` 2.11.0、`cv2` 4.8.0、`PIL` 10.0.0 都能匯入，平台為 `Windows-10-10.0.26100-SP0`。`pip check` 只回報「cmake 3.27.2 is not supported on this platform」，不影響安裝。這個 workflow 目前只在測試分支 `b3-windows-ci-test`，尚未合併到 `main`。

#### A-3. VLAttack 網頁環境：`requirements.txt` 乾淨安裝（B3）

```bash
git clone https://github.com/Tracy0Lin/Adversarial_Attack.git
cd Adversarial_Attack
python3.10 -m venv .venv_vlattack_web
. .venv_vlattack_web/bin/activate          # Windows：.venv_vlattack_web\Scripts\activate
pip install -r RADAR-Guard/VLAttack/requirements.txt
```

`requirements.txt` 內含 `clip @ git+https://github.com/openai/CLIP.git@...`，安裝時需要 Git 與網路。

乾淨安裝測試（2026-12-18，Linux x86_64，全新 Python 3.10.22 venv、pip 26.3.1）：安裝成功（exit 0）。匯入檢查 `torch` 2.2.2+cu121、`torchvision` 0.17.2+cu121、`sklearn` 1.6.1、`numpy` 1.26.4、`pandas` 2.3.3、`flask` 3.1.3、`transformers` 4.26.1、`timm` 0.4.12、`cv2` 4.5.5、`PIL` 10.4.0、`clip`、`lpips`、`joblib` 1.6.0、`scipy` 1.15.3 全部成功。`pip check` 只回報「decord 0.6.0 is not supported on this platform」，VLAttack 網頁程式沒有用到 decord。這台機器沒有 GPU，`torch.cuda.is_available()` 為 False，所以只驗證了安裝與匯入，沒有跑網頁推論。Windows 上的 `requirements.txt` 安裝尚未實測。

#### CUDA 版本（只列 repo 檔案或實際安裝紀錄中寫明的）

| 環境 | 檔案寫的內容 | 實際安裝紀錄 |
| --- | --- | --- |
| VLAttack 網頁與推論 | `requirements.txt` 寫 `torch==2.2.2`、`torchvision==0.17.2`，沒有寫 CUDA 版本或 `--index-url`；網站的 `系統/1_系統完整程式/poetry.lock` 列出 `nvidia-*-cu12` 12.1 套件 | Linux 全新安裝得到 `torch 2.2.2+cu121`（`torch.version.cuda` 為 12.1），並帶入 `nvidia-cuda-runtime-cu12==12.1.105` 等 cu12 套件。Windows 版 PyPI wheel 是否相同未驗證 |
| VLAttack 實驗（conda） | `environment.yaml` 列出 `nvidia-cuda-runtime-cu11==11.7.99` 等 cu11 套件，但沒有列 torch；`tensorflow-cpu==2.11.0` 是 CPU 版 | Linux 安裝時 fairscale、timm 會帶入 torch，得到 `torch 2.0.1+cu117`；Windows `windows-latest` 安裝得到 `torch 2.4.1+cpu`（該 runner 沒有 GPU） |
| VLAttack 實驗（pip） | `requirements_experiment.txt` 寫 `torch==1.13.1`、`torchvision==0.14.1`，沒有寫 CUDA 版本 | 未安裝測試 |
| VLAttack 攻擊 GPU 環境 `vlattack_gpu` | `實驗/程式/1_攻擊與資料建立/requirements-gpu.txt` 註明 torch 要另外從 `https://download.pytorch.org/whl/cu128` 安裝；實驗紀錄（如 `實驗/資料/BLIP/舊流程/steps100_alpha0.002_run1000/EXPERIMENT_REPORT.md`）寫 RTX 5060、PyTorch 2.11.0+cu128 | — |

### B. 啟動 VLAttack 網頁

需要 GPU 與 BLIP 權重。操作步驟見 [系統操作手冊](RADAR-Guard/VLAttack/文件/系統操作手冊.md)。主要環境變數：

| 變數 | 用途 |
| --- | --- |
| `VLATTACK_ROOT` | 含 `BLIP_attack` 與 `cleverhans` 的資料夾 |
| `VLATTACK_CHECKPOINTS_DIR` | 三個 BLIP `.pth` 所在資料夾 |

網頁入口為 `RADAR-Guard/VLAttack/系統/1_系統完整程式/app.py`（port 5005）。命令列版為同資料夾的 `radar_guard_cli.py`。`requirements.txt` 的 Linux 乾淨安裝紀錄見「A-3」。

### C. AttackVLM 單張攻擊與防禦（BLIP）

需要 GPU、LAVIS 與 CLIP。步驟見 [MU.md](RADAR-Guard/AttackVLM/MU.md)，入口為 `RADAR-Guard/AttackVLM/runtime/blip/tools/run_attack_cli.py` 與 `defend_cli.py`。

## 硬體需求

| 用途 | 需求 |
| --- | --- |
| CPU 驗算 | 一般電腦，不需 GPU |
| VLAttack 網頁與攻擊、AttackVLM 單張攻擊與防禦 | NVIDIA GPU。【待補】顯示卡型號與記憶體用量（待 B6 端到端驗收記錄） |
| 磁碟 | BLIP 權重約 4.5 GB；AttackVLM 資料 zip 共約 2.9 GB；VLAttack 圖片 zip 共約 13 GB（11 個） |

## 報告數字對照

VLAttack 相關的報告表號（依 2026-11-30 修改的報告稿《RADAR-Guard 完整修訂版》）：表 4.15 三種情境防禦結果、表 4.17 自然情境、表 4.19 平衡式測試、表 4.22 壓力測試、表 4.24 平衡式測試階段消融；逐表對照見 [VLAttack/REPORT_SOURCES.md](RADAR-Guard/VLAttack/REPORT_SOURCES.md) 的「報告表號對照」。AttackVLM 的表號對應待該負責人補。報告內容對應的資料檔與計算腳本：

| 報告內容 | 出處 |
| --- | --- |
| VLAttack 的攻擊成效、Stage 1 與 Stage 2、端到端 ASR | [VLAttack/REPORT_SOURCES.md](RADAR-Guard/VLAttack/REPORT_SOURCES.md) |
| AttackVLM 三個模型的數字與情境名稱 | [REPORT_SOURCES.md](RADAR-Guard/AttackVLM/REPORT_SOURCES.md) |

## 已知問題

### 報告數字

- **VLAttack 以計分表重算為準。**BLIP-VQA 自然情境 46.1%（攻擊當下紀錄為 46.2%）→ 24.0%，平衡式測試 100% → 40.9%，壓力測試 100% → 35.9%。期末簡報的 24.1%、36.0% 與「只做濾波」53.9% 和計分表差 0.1～0.2 個百分點，repo 採計分表數字，對照見 [VLAttack/REPORT_SOURCES.md](RADAR-Guard/VLAttack/REPORT_SOURCES.md)。
- VLAttack 實驗二的報告數字 40.9% 來自依題號分組的三折流程（`舊流程/exp2_success1000`）；實驗一、三來自依照片分組五折的主流程，同一主流程算出的實驗二為 39.5%。三個實驗的流程不同。
- 驗算腳本會回報 2 項不一致（皆為計分表旗標，見 [reproduction_audit/README.md](RADAR-Guard/VLAttack/重算工具/reproduction_audit/README.md)）。
- AttackVLM 的程式情境 `natural` 對應報告的自然情境，`stress` 對應平衡式測試。純攻擊沿用壓力測試攻擊側的 1,000 張結果，不是獨立抽樣。

### 缺少的程式與資料（受影響的結果無法從頭重跑）

- **VLAttack 五折模型與每折測試 ID（已補）**：原始檔當時沒有存檔，已於 2026-12-17 用 `重算工具/export_fold_models.py` 重新訓練並存檔於 `實驗/模型/五折/`：11/22 正式版（Exp1／Exp2 × cosine／角距四維）與主流程 sigma08_fixed（BLIP、Florence-2 的 Exp1／Exp2）共 8 組、40 個 `.joblib`，附每折測試 ID（`test_ids.csv`）。分折為 `GroupKFold(n_splits=5)`、依 `photo_id` 分組、不洗牌，搭配 RBF SVC（C=1、`class_weight=balanced`）；匯出時逐列比對 repo 內存的 OOF 分數，最大誤差 2.7e-12。Exp3 不分折，以 Exp2 全部資料訓練後套用。
- **Stable Diffusion 目標影像生成程式**：未找到產生 AttackVLM 目標圖的程式、prompt 與 seed，無法重建一模一樣的目標圖。
- **AttackVLM 十二組濾波選參、三種情境與消融的啟動與彙整腳本**：只保留正式輸出與部分腳本。
- **整合版網站的可攜性**：`RADAR-Guard/Web/` 的啟動腳本與即時引擎已改用部署環境變數，設定範本見 [Web/.env.example](RADAR-Guard/Web/.env.example)，操作方式見 [Web README](RADAR-Guard/Web/README.md)。各主機仍須建立自己的 `.env` 並設定模型、資料與 Python 路徑；乾淨環境安裝與跨機器端到端驗收尚未完成。

### 非原檔的腳本

VLAttack 有 8 支腳本在原電腦找不到原檔，另有 1 支為事後還原版。清單與說明見 [VLAttack README](RADAR-Guard/VLAttack/README.md) 的「無法復原或需要注意的項目」。

- 找不到原檔：`requirements_experiment.txt`、`2_訓練/train_stage1_svm.py`、`3_評估/compute_rpf1.py`、`3_評估/run_rotation_cos_vs_ang.py`、`4_報告產生/實驗二_cos_vs_角距_圖表/build_exp2_excel_and_figures.py`、`radar_guard_cli.py`、`vlattack_gpu_worker.py`、`templates/vlattack.html`。
- 還原版：`4_報告產生/regen_c1c7_by_difficulty.py`，已確認可重現全部 72 列。

### 路徑與環境

- VLAttack 分支的可執行程式已移除寫死的個人路徑，改用環境變數。AttackVLM 的 `scripts_original/` 與 `scripts/formal_runs/` 仍保留原實驗主機的 `/workspace/` 路徑（原始快照），重跑前需依 [MU.md](RADAR-Guard/AttackVLM/MU.md) 調整。
- `captioners.py` 預設的 gemma3 描述服務位址（`AIAGENT_BASE_URL`）是校內主機，外部無法使用；只影響該描述器，不影響其他流程。

## 授權與使用條款

[第三方授權與資料集條款](THIRD_PARTY_LICENSES.md) 列出本專題使用的程式、模型與資料集來源。公開 repo 或轉散布權重、圖片前，請先閱讀各上游頁面的完整條款；COCO 圖片版權仍屬原作者，Stable Diffusion v1.4 也有使用限制。

## 專題成果文件

- [RADAR-Guard A1 海報 PDF](RADAR-Guard/deliverables/poster/RADAR-Guard_A1_Poster.pdf)
- [RADAR-Guard 專題書面報告 PDF](RADAR-Guard/deliverables/report/RADAR-Guard_Final_Report.pdf)
