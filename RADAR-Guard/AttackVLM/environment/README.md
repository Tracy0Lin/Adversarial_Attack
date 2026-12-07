# AttackVLM 原實驗環境與新機驗收

`requirements.original-freeze.txt` 是 2026-12-06 從原實驗主機
`/workspace/projects/couser/environments/attackvlm/bin/python -m pip freeze`
取得的 **164 筆已安裝套件快照**。原檔 SHA-256：
`dda8ca696635b00f0759e911fe65ab91bd48f7415de66465a65628056d634fda`。
它保留 CLIP 的 Git commit 和 spaCy 英文模型的 wheel URL；這兩筆都是公開來源，沒有私有憑證。

| 項目 | 原環境記錄 |
| --- | --- |
| 平台 | Linux，Python 3.9.25 |
| GPU 套件 | `torch 2.5.1+cu121`、`torchvision 0.20.1+cu121`、`torchaudio 2.5.1+cu121` |
| 偵測器 | `numpy 1.23.5`、`scikit-learn 1.6.1`、`joblib 1.5.3` |
| 圖片描述與特徵 | `salesforce-lavis 1.0.2`、`transformers 4.26.1`、`opencv-python-headless 4.5.5.64`、`lpips 0.1.4`，另有固定 commit 的 CLIP |

原主機回報 `torch.cuda.is_available() == True`、1 張 CUDA 裝置；`decord`、`torch`、`torchvision`、`lavis.models`、`clip`、`transformers`、`sklearn`、`cv2`、`lpips` 的匯入均成功。**但**原環境執行 `python -m pip check` 回報 `decord 0.6.0 is not supported on this platform`，因此不能把原環境說成通過完整的 pip 相依性驗收；新環境也須獨立檢查此項。

## 從空白 Linux GPU 環境嘗試安裝

以下是**待驗收的候選步驟**，供有 NVIDIA GPU、相容驅動、Python 3.9 與網路存取的 Linux 主機使用；請建立新環境，不要修改原實驗環境。官方 [PyTorch 舊版安裝頁](https://pytorch.org/get-started/previous-versions/) 列出 2.5.1／0.20.1／2.5.1 的 CUDA 12.1 指令。下列第二步仍會連線到 PyPI、PyTorch wheel 索引與兩個公開 GitHub 來源。

```bash
cd /path/to/Adversarial_Attack/RADAR-Guard/AttackVLM
python3.9 -m venv /path/to/new-attackvlm-env
source /path/to/new-attackvlm-env/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environment/requirements.original-freeze.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121
```

安裝後至少執行：

```bash
python -m pip check
python - <<'PY'
import sys
import torch, torchvision, lavis.models, clip, transformers, sklearn, cv2, lpips
print('Python:', sys.version.split()[0])
print('Torch:', torch.__version__)
print('CUDA:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())
assert sys.version_info[:2] == (3, 9)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1
PY
python scripts/verify_reported_numbers.py
python scripts/verify_sss_calibration.py
python scripts/verify_sd14_targets.py
```

原實驗環境已另以各一組 GIT／ViT-GPT2 自然情境圖片完成描述、CLIP 特徵、部署分流的 GPU 小樣本測試，並以四情境各 1,000 組**已保存描述**完成 CLIP 特徵與部署分流的精確核對，詳見 [GPU_SMOKE_AUDIT.md](../GPU_SMOKE_AUDIT.md)。這不代替**全新 GPU 環境**的安裝、BLIP 單張攻擊／防禦與三模型全資料圖片級測試。第三方 BLIP、CLIP、GIT、ViT-GPT2、SD v1.4 權重不在此快照；SD v1.4 原始生成器還需要其上游 `ldm` 程式碼。這份 `pip freeze` 沒有每個下載 wheel 的 SHA-256，也沒有新環境安裝日誌，**目前不能宣稱是一份已驗收的可重現鎖檔**。安裝指令失敗時應記錄錯誤並修正候選配方，不應覆寫保存的原環境快照。
