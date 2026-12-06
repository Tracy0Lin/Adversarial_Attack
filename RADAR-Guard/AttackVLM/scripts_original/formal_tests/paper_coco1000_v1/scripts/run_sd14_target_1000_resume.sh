#!/usr/bin/env bash
set -euo pipefail

PROJECT="/workspace/projects/couser/AttackVLM_Official_Reproduction"
EXP_ROOT="$PROJECT/formal_tests/paper_coco1000_v1"

SD_ROOT="/workspace/projects/couser/stable_diffusion/official_code"
SD_PY="/workspace/projects/couser/environments/stable_diffusion/bin/python"

GEN_SCRIPT="$EXP_ROOT/scripts/txt2img_coco_per_prompt_seed.py"
CAPTIONS="$EXP_ROOT/captions/target_captions_1000.txt"

CONFIG="$SD_ROOT/configs/stable-diffusion/v1-inference.yaml"
CKPT="$SD_ROOT/models/ldm/stable-diffusion-v1/sd-v1-4-full-ema.ckpt"

OUTPUT_ROOT="$EXP_ROOT/data/target_images_sd14_1000_perseed_v1"
SAMPLES_DIR="$OUTPUT_ROOT/samples"
STATE_DIR="$EXP_ROOT/formal1000"

mkdir -p "$SAMPLES_DIR" "$STATE_DIR"

echo "===== 等待 GPU ====="

while true; do
    IFS=',' read -r USED FREE UTIL TEMP < <(
        nvidia-smi \
          --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu \
          --format=csv,noheader,nounits |
        head -n 1 |
        tr -d ' '
    )

    echo "$(date -Is) | used=${USED}MiB free=${FREE}MiB util=${UTIL}% temp=${TEMP}C"

    if [ "$FREE" -ge 12000 ] && [ "$UTIL" -le 10 ]; then
        echo "GPU_READY"
        break
    fi

    sleep 60
done

DONE="$(
"$SD_PY" - "$SAMPLES_DIR" <<'PY'
import sys
from pathlib import Path
from PIL import Image

samples_dir = Path(sys.argv[1])
samples_dir.mkdir(parents=True, exist_ok=True)

all_files = sorted(
    path for path in samples_dir.iterdir()
    if path.is_file()
)

non_png = [
    path.name for path in all_files
    if path.suffix.lower() != ".png"
]

if non_png:
    raise RuntimeError(
        f"samples 目錄包含非 PNG 檔案：{non_png[:10]}"
    )

png_files = sorted(samples_dir.glob("*.png"))

if len(png_files) > 1000:
    raise RuntimeError(
        f"正式圖片已超過 1000 張：{len(png_files)}"
    )

expected_names = [
    f"{index:05d}.png"
    for index in range(len(png_files))
]
actual_names = [path.name for path in png_files]

if actual_names != expected_names:
    raise RuntimeError(
        "既有正式圖片檔名不連續，停止續跑"
    )

for path in png_files:
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise RuntimeError(
                f"{path.name} 尺寸錯誤：{image.size}"
            )

        if image.mode != "RGB":
            raise RuntimeError(
                f"{path.name} 模式錯誤：{image.mode}"
            )

        image.verify()

print(len(png_files))
PY
)"

echo "已完成正式圖片數：$DONE"

if [ "$DONE" -eq 1000 ]; then
    echo "正式 1000 張先前已經完成"
    echo "SD14_TARGET_1000_VALIDATION_OK"
    exit 0
fi

REMAINING_FILE="$STATE_DIR/target_captions_remaining.txt"
tail -n "+$((DONE + 1))" "$CAPTIONS" > "$REMAINING_FILE"

REMAINING_COUNT="$(awk 'END {print NR}' "$REMAINING_FILE")"
EXPECTED_REMAINING="$((1000 - DONE))"
START_SEED="$((2024 + DONE))"

if [ "$REMAINING_COUNT" -ne "$EXPECTED_REMAINING" ]; then
    echo "剩餘 Caption 數量錯誤"
    echo "實際：$REMAINING_COUNT"
    echo "預期：$EXPECTED_REMAINING"
    exit 1
fi

echo "===== 正式生成開始 ====="
echo "既有圖片：$DONE"
echo "剩餘圖片：$REMAINING_COUNT"
echo "本次起始 seed：$START_SEED"
echo "輸出目錄：$OUTPUT_ROOT"

cd "$SD_ROOT"

"$SD_PY" "$GEN_SCRIPT" \
    --from-file "$REMAINING_FILE" \
    --outdir "$OUTPUT_ROOT" \
    --config "$CONFIG" \
    --ckpt "$CKPT" \
    --ddim_steps 50 \
    --plms \
    --ddim_eta 0.0 \
    --n_iter 1 \
    --H 512 \
    --W 512 \
    --n_samples 1 \
    --scale 7.5 \
    --seed "$START_SEED" \
    --precision autocast \
    --skip_grid

"$SD_PY" - "$SAMPLES_DIR" <<'PY'
import sys
from pathlib import Path
from PIL import Image

samples_dir = Path(sys.argv[1])
png_files = sorted(samples_dir.glob("*.png"))

expected_names = [
    f"{index:05d}.png"
    for index in range(1000)
]
actual_names = [path.name for path in png_files]

if actual_names != expected_names:
    raise RuntimeError(
        f"正式圖片不完整：目前 {len(png_files)} 張"
    )

for path in png_files:
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise RuntimeError(
                f"{path.name} 尺寸錯誤：{image.size}"
            )

        if image.mode != "RGB":
            raise RuntimeError(
                f"{path.name} 模式錯誤：{image.mode}"
            )

        image.verify()

print("正式 Raw 圖片數：", len(png_files))
print("全部為 512×512 RGB：True")
print("SD14_TARGET_1000_VALIDATION_OK")
PY
