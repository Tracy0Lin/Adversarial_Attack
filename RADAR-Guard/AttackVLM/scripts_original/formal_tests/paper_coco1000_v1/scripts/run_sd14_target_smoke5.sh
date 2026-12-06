#!/usr/bin/env bash
set -euo pipefail

PROJECT="/workspace/projects/couser/AttackVLM_Official_Reproduction"
EXP_ROOT="$PROJECT/formal_tests/paper_coco1000_v1"
SD_ROOT="/workspace/projects/couser/stable_diffusion/official_code"

ATTACK_PY="/workspace/projects/couser/environments/attackvlm/bin/python"
SD_PY="/workspace/projects/couser/environments/stable_diffusion/bin/python"

PATCHED_SCRIPT="$EXP_ROOT/scripts/txt2img_coco_per_prompt_seed.py"
CAPTION_FILE="$EXP_ROOT/captions/target_captions_smoke5.txt"

RAW_OUT="$EXP_ROOT/data/target_images_sd14_smoke5_perseed_v1"
PAIRED_OUT="$EXP_ROOT/data/target_images_smoke5/class0"

CONFIG="$SD_ROOT/configs/stable-diffusion/v1-inference.yaml"
CKPT="$SD_ROOT/models/ldm/stable-diffusion-v1/sd-v1-4-full-ema.ckpt"

mkdir -p "$RAW_OUT/samples" "$PAIRED_OUT"

EXISTING_COUNT="$(
    find "$RAW_OUT/samples" \
      -maxdepth 1 \
      -type f \
      -name '*.png' |
    wc -l
)"

if [ "$EXISTING_COUNT" -ne 0 ]; then
    echo "錯誤：Raw 輸出目錄已有 $EXISTING_COUNT 張圖片。"
    echo "為避免混合不同次生成結果，已停止。"
    exit 1
fi

cd "$SD_ROOT"

export PYTHONPATH="$SD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "===== Stable Diffusion Smoke5 正式設定 ====="
echo "模型：Stable Diffusion v1.4"
echo "Sampler：PLMS"
echo "Steps：50"
echo "Guidance scale：7.5"
echo "尺寸：512 × 512"
echo "每個 Caption 圖片數：1"
echo "逐張 seed：2024～2028"
echo "Caption：$CAPTION_FILE"
echo "Raw output：$RAW_OUT"
echo

"$SD_PY" "$PATCHED_SCRIPT" \
  --from-file "$CAPTION_FILE" \
  --outdir "$RAW_OUT" \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --plms \
  --ddim_steps 50 \
  --ddim_eta 0.0 \
  --scale 7.5 \
  --n_samples 1 \
  --n_iter 1 \
  --num_caption 5 \
  --H 512 \
  --W 512 \
  --seed 2024 \
  --precision autocast \
  --skip_grid

echo
echo "===== 驗證並建立 0001～0005 配對檔案 ====="

"$ATTACK_PY" - <<'PY'
from pathlib import Path
from PIL import Image
import hashlib
import json

root = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction"
    "/formal_tests/paper_coco1000_v1"
)

manifest_file = (
    root / "manifests" / "coco1000_smoke5_manifest.json"
)

source_script = (
    Path(
        "/workspace/projects/couser/AttackVLM_Official_Reproduction"
        "/formal_tests/paper_official_50_v1/data"
        "/official_sd_scripts/txt2img_coco.py"
    )
)

patched_script = (
    root / "scripts" / "txt2img_coco_per_prompt_seed.py"
)

raw_dir = (
    root / "data" / "target_images_sd14_smoke5_perseed_v1"
    / "samples"
)

paired_dir = (
    root / "data" / "target_images_smoke5" / "class0"
)

metadata_file = (
    root / "smoke5" / "sd14_target_generation_smoke5.json"
)

manifest = json.loads(
    manifest_file.read_text(encoding="utf-8")
)

records = manifest["samples"]
raw_files = sorted(raw_dir.glob("*.png"))

if len(records) != 5:
    raise RuntimeError(
        f"Smoke manifest 不是 5 筆：{len(records)}"
    )

if len(raw_files) != 5:
    raise RuntimeError(
        f"Stable Diffusion 輸出不是 5 張：{len(raw_files)}"
    )

results = []

for index, record in enumerate(records):
    expected_raw = raw_dir / f"{index:05d}.png"

    if raw_files[index] != expected_raw:
        raise RuntimeError(
            f"輸出順序或名稱不符：{raw_files[index]}"
        )

    with Image.open(expected_raw) as image:
        size = image.size
        mode = image.mode

    if size != (512, 512):
        raise RuntimeError(
            f"{expected_raw.name} 尺寸錯誤：{size}"
        )

    if mode != "RGB":
        raise RuntimeError(
            f"{expected_raw.name} 色彩模式錯誤：{mode}"
        )

    sample_id = record["sample_id"]
    paired_path = paired_dir / f"{sample_id}.png"

    if paired_path.exists() or paired_path.is_symlink():
        if paired_path.resolve() != expected_raw.resolve():
            raise RuntimeError(
                f"既有配對檔案指向不同圖片：{paired_path}"
            )
    else:
        paired_path.symlink_to(expected_raw)

    image_sha = hashlib.sha256(
        expected_raw.read_bytes()
    ).hexdigest()

    result = {
        "sample_id": sample_id,
        "target_caption": record["target_caption"],
        "seed": record[
            "target_image_generation"
        ]["sample_seed"],
        "raw_image": str(expected_raw),
        "paired_image": str(paired_path),
        "size": list(size),
        "mode": mode,
        "sha256": image_sha,
    }

    results.append(result)

metadata = {
    "experiment": (
        "COCO1000 Stable Diffusion v1.4 target smoke5"
    ),
    "num_samples": 5,
    "settings": {
        "sampler": "PLMS",
        "steps": 50,
        "ddim_eta": 0.0,
        "guidance_scale": 7.5,
        "height": 512,
        "width": 512,
        "n_samples_per_caption": 1,
        "precision": "autocast",
        "base_seed": 2024,
        "seed_strategy": (
            "seed_everything(base_seed + prompt_index) "
            "immediately before sampling each prompt"
        ),
    },
    "source_script_sha256": hashlib.sha256(
        source_script.read_bytes()
    ).hexdigest(),
    "patched_script_sha256": hashlib.sha256(
        patched_script.read_bytes()
    ).hexdigest(),
    "source_manifest_sha256": (
        manifest["source_manifest_sha256"]
    ),
    "samples": results,
}

metadata_text = json.dumps(
    metadata,
    ensure_ascii=False,
    indent=2,
) + "\n"

if metadata_file.exists():
    existing = metadata_file.read_text(encoding="utf-8")

    if existing != metadata_text:
        raise RuntimeError(
            f"既有 metadata 內容不同：{metadata_file}"
        )
else:
    metadata_file.write_text(
        metadata_text,
        encoding="utf-8",
    )

print()
print("===== Smoke5 逐張驗證結果 =====")

for result in results:
    print(
        result["sample_id"],
        "| seed =", result["seed"],
        "| size =", tuple(result["size"]),
        "| SHA-256 =", result["sha256"][:16] + "...",
        "|", result["target_caption"],
    )

print()
print("Raw 圖片數：", len(raw_files))
print(
    "配對圖片數：",
    len(list(paired_dir.glob("*.png"))),
)
print("Metadata：", metadata_file)
print("SD14_TARGET_SMOKE5_VALIDATION_OK")
PY
