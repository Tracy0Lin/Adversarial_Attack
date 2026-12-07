"""VLAttack sample API bridge with per-sample TC-VAD details.

Place this file as /workspace/Web/vlattack_bridge.py. It keeps the existing
catalog API shape and enriches each sample with that sample's own saved CSV row.
It never substitutes captions from another sample.
"""
from __future__ import annotations

import csv
import contextlib
import json
import os
import random
import re
import subprocess
import sys
import threading
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_CAPTION_WORKER_MODE = (
    __name__ == "__main__"
    and len(sys.argv) > 1
    and sys.argv[1] == "--caption-worker"
)

if _CAPTION_WORKER_MODE:
    # The configured BLIP Python may not have Flask installed. In worker mode
    # this file only runs inference; the Flask routes are never called.
    class _WorkerBlueprint:
        def post(self, *_args, **_kwargs):
            return lambda function: function

    caption_blueprint = _WorkerBlueprint()
    jsonify = request = None
else:
    from flask import Blueprint, jsonify, request

    caption_blueprint = Blueprint("vlattack_captions", __name__)

ROOT = Path(__file__).resolve().parent
CATALOG_PATH = ROOT / "data" / "vlattack_demo" / "catalog.json"
STAGE1_CSV_PATH = Path(os.environ.get(
    "VLATTACK_STAGE1_CSV",
    ROOT / "BLIP_attack" / "output" / "VQA" / "exp1_mixed1000" /
    "tcvad_stage1_4_academic_dataset.csv",
)).expanduser()
DEFAULT_VLATTACK_ROOT = Path(os.environ.get("VLATTACK_ROOT", str(ROOT / "VLAttack")))

FEATURE_KEYS = ("d_center", "d_iqr", "d_tail", "d_q95")
CAPTION_METHODS = {"rotate_5", "scale_crop_mild"}
CAPTION_CACHE_DIR = ROOT / "data" / "vlattack_demo" / "caption_cache"
CAPTION_PYTHON = os.environ.get(
    "VLATTACK_CAPTION_PYTHON",
    "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable,
)
BLIP_ROOT = Path(os.environ.get("VLATTACK_BLIP_ROOT", ROOT / "VLAttack" / "BLIP_attack")).resolve()
BLIP_CHECKPOINT = Path(os.environ.get(
    "VLATTACK_BLIP_CHECKPOINT",
    BLIP_ROOT / "checkpoints" / "model_base_caption_capfilt_large.pth",
)).resolve()
_caption_lock = threading.Lock()


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, Any]:
    if not CATALOG_PATH.is_file():
        raise FileNotFoundError(
            f"找不到 {CATALOG_PATH}。請先確認 data/vlattack_demo/catalog.json。"
        )
    with CATALOG_PATH.open(encoding="utf-8") as f:
        catalog = json.load(f)
    catalog["vlattack_root"] = str(DEFAULT_VLATTACK_ROOT)
    catalog["vlattack_root_exists"] = DEFAULT_VLATTACK_ROOT.is_dir()
    return catalog


METHOD_EFFECTS = {
    "asr": 0.462,
    "mean_ssim": 0.8003,
    "residual_asr": {
        "none": 46.2,
        "mild_resize": 74.46,
        "gaussian_3x3": 57.14,
        "gaussian_5x5": 37.01,
        "resize_gaussian": 41.34,
    },
    "end_to_end_j": {
        "stage1_high_only": 0.232,
        "answer_flip": 0.370,
        "flip_count": 0.387,
    },
}

DISPLAY = {
    "A_correct_clean": "正確放行",
    "B_correct_attack": "成功攔截",
    "C_false_alarm": "假警報",
    "D_miss_attack": "漏抓",
    "E_clean_mid": "中風險（乾淨）",
    "F_boundary": "邊界",
    "G_attack_mid": "中風險走完二階",
}


def _normalise_id(value: Any) -> str:
    text = str(value or "").strip()
    # pandas may serialize integer-looking IDs as e.g. 393225001.0.
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _csv_attack_record(question_id: Any, method: str) -> dict[str, Any] | None:
    """Find this exact sample + method's VLAttack row; never use another ID."""
    if not STAGE1_CSV_PATH.is_file():
        return None
    qid = _normalise_id(question_id)
    candidates: list[dict[str, str]] = []
    with STAGE1_CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if _normalise_id(row.get("image_id")) != qid:
                continue
            if str(row.get("method_type", "")).strip() != str(method).strip():
                continue
            attack_type = str(row.get("attack_type", "")).strip().lower()
            if attack_type in {"vlattack", "attack", "atk", "adversarial"}:
                candidates.append(row)
    if not candidates:
        return None

    # A partial rerun may leave a blank duplicate after the completed row.
    row = next(
        (item for item in reversed(candidates)
         if _json_list(item.get("captions_json") or item.get("captions"))),
        candidates[-1],
    )
    captions = _json_list(row.get("captions_json") or row.get("captions"))
    names = _json_list(row.get("caption_names_json") or row.get("caption_names"))
    if not names and captions:
        names = ["原圖"] + [f"固定轉換 {i}" for i in range(1, len(captions))]
    features: dict[str, float | None] = {}
    for key in FEATURE_KEYS:
        try:
            raw = row.get(key, "")
            features[key] = float(raw) if raw not in (None, "") else None
        except (TypeError, ValueError):
            features[key] = None

    return {
        "method_type": method,
        "features": features,
        "captions": [str(item) for item in captions],
        "caption_names": [str(item) for item in names],
        "n_captions": len(captions),
    }


def list_samples() -> list[dict[str, Any]]:
    return [
        {
            "id": sample["id"],
            "label": DISPLAY.get(sample["id"], sample["id"]),
            "question": sample["question"],
            "why": sample["why"],
            "feed": sample["feed"],
            "attack_success": sample["attack_success"],
            "risk_bin": sample["stage1"]["risk_bin"],
            "thumb": sample["images"]["ori"],
        }
        for sample in load_catalog()["samples"]
    ]


def get_sample(sample_id: str) -> dict[str, Any] | None:
    for original in load_catalog()["samples"]:
        if original["id"] != sample_id and _normalise_id(original.get("question_id")) != _normalise_id(sample_id):
            continue

        sample = deepcopy(original)
        stage = sample.setdefault("stage1", {})
        method = str(stage.get("method") or "rotate_5")
        record = _csv_attack_record(sample.get("question_id"), method)
        if record is not None:
            # The existing UI reads stage1.methods for the caption/features
            # modal, and stage1.attack for the already-saved risk routing.
            stage["methods"] = {method: {"attack": record}}
            stage.setdefault("attack", {}).update({
                "method_type": method,
                "features": record["features"],
                "captions": record["captions"],
                "caption_names": record["caption_names"],
                "n_captions": record["n_captions"],
            })
        return sample
    return None


def _catalog_sample(sample_id: str) -> dict[str, Any] | None:
    for sample in load_catalog()["samples"]:
        if (sample.get("id") == sample_id or
                _normalise_id(sample.get("question_id")) == _normalise_id(sample_id)):
            return sample
    return None


def _local_static_image(public_url: str) -> Path:
    prefix = "/static/"
    if not isinstance(public_url, str) or not public_url.startswith(prefix):
        raise ValueError("案例圖片路徑不是本站 static 路徑")
    static_root = (ROOT / "static").resolve()
    image_path = (static_root / public_url[len(prefix):]).resolve()
    if not image_path.is_relative_to(static_root):
        raise ValueError("案例圖片路徑無效")
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到案例攻擊圖：{image_path}")
    return image_path


def _caption_cache_path(sample: dict[str, Any], method: str, image_path: Path) -> Path:
    qid = _normalise_id(sample.get("question_id"))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", qid):
        raise ValueError("案例 question_id 格式不正確")
    stat = image_path.stat()
    fingerprint = f"{stat.st_size}-{stat.st_mtime_ns}"
    return CAPTION_CACHE_DIR / f"{qid}_{method}_{fingerprint}.json"


def _generate_sample_captions(sample: dict[str, Any], method: str) -> dict[str, Any]:
    if method not in CAPTION_METHODS:
        raise ValueError(f"不支援的轉換設定：{method}")
    image_path = _local_static_image(sample["images"]["atk"])
    cache_path = _caption_cache_path(sample, method, image_path)
    if cache_path.is_file():
        with cache_path.open(encoding="utf-8") as f:
            return json.load(f)

    if not BLIP_CHECKPOINT.is_file():
        raise FileNotFoundError(f"找不到 BLIP 模型權重：{BLIP_CHECKPOINT}")

    completed = subprocess.run(
        [
            CAPTION_PYTHON, str(Path(__file__).resolve()), "--caption-worker",
            "--image", str(image_path),
            "--image-id", _normalise_id(sample["question_id"]),
            "--method", method,
            "--blip-root", str(BLIP_ROOT),
            "--checkpoint", str(BLIP_CHECKPOINT),
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONUNBUFFERED": "1"}, check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "未知錯誤")[-2500:]
        raise RuntimeError(f"BLIP 產生描述失敗：{detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"BLIP 工作程式沒有回傳 JSON：{completed.stdout[-1000:]}") from exc
    captions = result.get("captions")
    if not isinstance(captions, list) or len(captions) != 11:
        raise RuntimeError(f"BLIP 應回傳 11 句，實際收到 {len(captions) if isinstance(captions, list) else 0} 句")

    CAPTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(temp_path, cache_path)
    return result


def _run_caption_worker() -> int:
    """CLI entry point used by the API subprocess; kept in this same file."""
    import argparse
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--caption-worker", action="store_true")
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--method", choices=tuple(sorted(CAPTION_METHODS)), required=True)
    parser.add_argument("--blip-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    blip_root = Path(args.blip_root).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    image_path = Path(args.image).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到案例攻擊圖：{image_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到 BLIP checkpoint：{checkpoint}")
    if not (blip_root / "models" / "blip.py").is_file():
        raise FileNotFoundError(f"找不到 BLIP 程式：{blip_root / 'models' / 'blip.py'}")

    import torch
    import torchvision.transforms.functional as TF
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    sys.path.insert(0, str(blip_root))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    old_cwd = Path.cwd()
    try:
        os.chdir(blip_root)
        with contextlib.redirect_stdout(sys.stderr):
            from models.blip import blip_decoder
            model = blip_decoder(pretrained=str(checkpoint), image_size=384, vit="base")
            model = model.to(device)
            model.eval()
    finally:
        os.chdir(old_cwd)

    processor = transforms.Compose([
        transforms.Resize((384, 384), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711),
        ),
    ])

    def caption(pil_image: Image.Image) -> str:
        tensor = processor(pil_image.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            texts = model.generate(tensor, sample=False, num_beams=3)
        return str(texts[0]).strip() if texts else ""

    image = Image.open(image_path).convert("RGB").resize((384, 384))
    captions = [caption(image)]
    names = ["原圖"]
    for i in range(10):
        rng = random.Random(f"42|{args.image_id}|{args.method}|atk|{i}")
        if args.method == "rotate_5":
            angle = rng.choice([-5.0, 5.0])
            transformed = TF.rotate(
                image, angle, interpolation=InterpolationMode.BILINEAR, fill=0
            )
            name = f"rotate_{angle:+g}"
        else:
            scale = rng.uniform(0.95, 1.0)
            width, height = image.size
            crop_width = max(10, int(width * scale))
            crop_height = max(10, int(height * scale))
            transformed = TF.center_crop(image, [crop_height, crop_width])
            transformed = transformed.resize((width, height), Image.BILINEAR)
            name = f"scale_crop_{scale:.4f}"
        captions.append(caption(transformed))
        names.append(name)

    if len(captions) != 11 or any(not text for text in captions):
        raise RuntimeError(f"BLIP 描述不完整：收到 {len(captions)} 句")
    print(json.dumps({
        "image_id": args.image_id,
        "method_type": args.method,
        "device": device,
        "captions": captions,
        "caption_names": names,
        "n_captions": len(captions),
    }, ensure_ascii=False))
    return 0


@caption_blueprint.post("/api/vlattack/live/captions")
def generate_live_captions_api():
    """Generate/cache captions for the current live attack image on demand."""
    payload = request.get_json(silent=True) or {}
    job_id = str(payload.get("job_id") or "").strip()
    image_url = str(payload.get("image_url") or "").strip()
    method = str(payload.get("method") or "rotate_5")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
        return jsonify({"error": "缺少或無效的攻擊工作 ID"}), 400
    if method not in CAPTION_METHODS:
        return jsonify({"error": "不支援的轉換設定"}), 400

    # Accept only this app's generated attack files, never arbitrary server paths.
    parsed_path = urlparse(image_url).path if image_url.startswith(("http://", "https://")) else image_url
    marker = "/static/results/"
    marker_index = parsed_path.find(marker)
    if marker_index < 0:
        return jsonify({"error": "攻擊圖片必須位於本站 static/results"}), 400
    local_url = parsed_path[marker_index:]
    try:
        image_path = _local_static_image(local_url)
        stat = image_path.stat()
        CAPTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = CAPTION_CACHE_DIR / f"live_{job_id}_{method}_{stat.st_size}-{stat.st_mtime_ns}.json"
        if cache_path.is_file():
            with cache_path.open(encoding="utf-8") as f:
                result = json.load(f)
            return jsonify(result)
        if not BLIP_CHECKPOINT.is_file():
            raise FileNotFoundError(f"找不到 BLIP 模型權重：{BLIP_CHECKPOINT}")

        with _caption_lock:
            if cache_path.is_file():
                with cache_path.open(encoding="utf-8") as f:
                    result = json.load(f)
            else:
                completed = subprocess.run(
                    [
                        CAPTION_PYTHON, str(Path(__file__).resolve()), "--caption-worker",
                        "--image", str(image_path), "--image-id", job_id,
                        "--method", method, "--blip-root", str(BLIP_ROOT),
                        "--checkpoint", str(BLIP_CHECKPOINT),
                    ],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=900,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"}, check=False,
                )
                if completed.returncode != 0:
                    detail = (completed.stderr or completed.stdout or "未知錯誤")[-2500:]
                    raise RuntimeError(f"BLIP 產生描述失敗：{detail}")
                try:
                    result = json.loads(completed.stdout)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"BLIP 工作程式沒有回傳 JSON：{completed.stdout[-1000:]}") from exc
                captions = result.get("captions")
                if not isinstance(captions, list) or len(captions) != 11:
                    raise RuntimeError(f"BLIP 應回傳 11 句，實際收到 {len(captions) if isinstance(captions, list) else 0} 句")
                temp_path = cache_path.with_suffix(".tmp")
                temp_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                os.replace(temp_path, cache_path)
        return jsonify(result)
    except subprocess.TimeoutExpired:
        return jsonify({"error": "BLIP 描述運算逾時；請稍後重試。"}), 504
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@caption_blueprint.post("/api/vlattack/sample/<sample_id>/captions")
def generate_sample_captions_api(sample_id: str):
    """Generate once on first risk-flow request, then serve the saved captions."""
    sample = _catalog_sample(sample_id)
    if sample is None:
        return jsonify({"error": f"找不到樣本 {sample_id}"}), 404
    payload = request.get_json(silent=True) or {}
    method = str(payload.get("method") or sample.get("stage1", {}).get("method") or "rotate_5")
    if method not in CAPTION_METHODS:
        return jsonify({"error": "不支援的轉換設定"}), 400

    # Reuse a complete exact-sample CSV row if it exists; otherwise generate
    # just this sample on demand and persist a small per-image JSON cache.
    csv_record = _csv_attack_record(sample.get("question_id"), method)
    if csv_record and len(csv_record.get("captions", [])) == 11:
        return jsonify({**csv_record, "image_id": _normalise_id(sample["question_id"]), "cached": True})
    try:
        with _caption_lock:
            result = _generate_sample_captions(sample, method)
        return jsonify({**result, "cached": True})
    except subprocess.TimeoutExpired:
        return jsonify({"error": "BLIP 描述運算逾時；請稍後重試。"}), 504
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--caption-worker":
    try:
        raise SystemExit(_run_caption_worker())
    except Exception as exc:
        print(f"caption worker error: {exc}", file=sys.stderr)
        raise
