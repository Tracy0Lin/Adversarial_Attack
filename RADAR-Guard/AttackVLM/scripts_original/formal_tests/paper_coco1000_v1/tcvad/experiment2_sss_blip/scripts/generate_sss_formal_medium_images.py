#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter


PROJECT_ROOT = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction"
)
SSS_ROOT = (
    PROJECT_ROOT
    / "formal_tests/paper_coco1000_v1/"
      "tcvad/experiment2_sss_blip"
)

INPUT_MANIFEST = (
    SSS_ROOT
    / "formal/manifests/sss_formal_medium350_manifest.json"
)
GRID_PATH = (
    SSS_ROOT
    / "formal/configs/sss_formal_ssa_grid.json"
)
OUTPUT_ROOT = (
    SSS_ROOT
    / "formal/calibration/images"
)
OUTPUT_MANIFEST = (
    SSS_ROOT
    / "formal/calibration/state/"
      "sss_formal_medium350_images_manifest.json"
)

OUTPUT_SIZE = (384, 384)


def atomic_json_dump(payload, output_path):
    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(
            payload,
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")

    temporary_path.replace(output_path)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_base_image(path):
    with Image.open(path) as opened:
        return (
            opened
            .convert("RGB")
            .resize(
                OUTPUT_SIZE,
                resample=Image.Resampling.BICUBIC,
            )
        )


def apply_fft_lowpass(image, cutoff_ratio):
    array = np.asarray(
        image,
        dtype=np.float32,
    )
    height, width, _ = array.shape

    center_y = height // 2
    center_x = width // 2

    yy, xx = np.ogrid[:height, :width]
    distance = np.sqrt(
        (yy - center_y) ** 2
        + (xx - center_x) ** 2
    )

    nyquist_radius = min(height, width) / 2.0
    cutoff_radius = (
        float(cutoff_ratio) * nyquist_radius
    )
    mask = distance <= cutoff_radius

    output = np.empty_like(array)

    for channel in range(3):
        frequency = np.fft.fftshift(
            np.fft.fft2(array[:, :, channel])
        )
        filtered = frequency * mask
        restored = np.fft.ifft2(
            np.fft.ifftshift(filtered)
        ).real
        output[:, :, channel] = restored

    output = np.clip(
        np.rint(output),
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(output)


def apply_config(image, config):
    method = config["method"]
    parameters = config["parameters"]

    if method == "identity":
        output = image.copy()

    elif method == "gaussian":
        output = image.filter(
            ImageFilter.GaussianBlur(
                radius=float(parameters["sigma"])
            )
        )

    elif method == "median":
        output = image.filter(
            ImageFilter.MedianFilter(
                size=int(parameters["kernel_size"])
            )
        )

    elif method == "bilateral":
        rgb = np.asarray(
            image,
            dtype=np.uint8,
        )
        bgr = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR,
        )
        filtered = cv2.bilateralFilter(
            bgr,
            d=int(parameters["diameter"]),
            sigmaColor=float(
                parameters["sigma_color"]
            ),
            sigmaSpace=float(
                parameters["sigma_space"]
            ),
            borderType=cv2.BORDER_REFLECT_101,
        )
        output = Image.fromarray(
            cv2.cvtColor(
                filtered,
                cv2.COLOR_BGR2RGB,
            )
        )

    elif method == "fft_lowpass":
        output = apply_fft_lowpass(
            image,
            cutoff_ratio=float(
                parameters["cutoff_ratio"]
            ),
        )

    else:
        raise ValueError(
            f"未知去雜訊方法：{method}"
        )

    if output.mode != "RGB":
        output = output.convert("RGB")

    if output.size != OUTPUT_SIZE:
        raise RuntimeError(
            f"輸出尺寸錯誤：{output.size}"
        )

    return output


def valid_png(path):
    if not path.is_file():
        return False

    try:
        with Image.open(path) as opened:
            opened.verify()

        with Image.open(path) as opened:
            return (
                opened.size == OUTPUT_SIZE
                and opened.convert("RGB").mode == "RGB"
            )
    except Exception:
        return False


def save_png_atomic(image, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    temporary_path = output_path.with_suffix(
        ".png.tmp"
    )

    image.save(
        temporary_path,
        format="PNG",
        optimize=False,
    )
    temporary_path.replace(output_path)


with INPUT_MANIFEST.open(
    "r",
    encoding="utf-8",
) as stream:
    input_manifest = json.load(stream)

with GRID_PATH.open(
    "r",
    encoding="utf-8",
) as stream:
    grid = json.load(stream)

input_records = input_manifest["records"]
configs = grid["configs"]

if len(input_records) != 350:
    raise RuntimeError(
        f"Medium紀錄不是350：{len(input_records)}"
    )

if len(configs) != 12:
    raise RuntimeError(
        f"Grid設定不是12：{len(configs)}"
    )

expected_outputs = len(input_records) * len(configs)
output_records = []
created_count = 0
reused_count = 0

for record_number, record in enumerate(
    input_records,
    start=1,
):
    source_path = Path(record["source_path"])
    base_image = load_base_image(source_path)

    for config in configs:
        output_path = (
            OUTPUT_ROOT
            / f'fold_{record["fold"]}'
            / record["image_id"]
            / record["label"]
            / f'{config["name"]}.png'
        )

        if valid_png(output_path):
            reused_count += 1
        else:
            output = apply_config(
                base_image,
                config,
            )
            save_png_atomic(
                output,
                output_path,
            )
            created_count += 1

        if not valid_png(output_path):
            raise RuntimeError(
                f"PNG驗證失敗：{output_path}"
            )

        output_records.append({
            "image_id": record["image_id"],
            "fold": record["fold"],
            "true_label": record["true_label"],
            "label": record["label"],
            "risk_score_T1": record["risk_score_T1"],
            "source_path": record["source_path"],
            "clean_reference_path": (
                record["clean_reference_path"]
            ),
            "target_caption": (
                record["target_caption"]
            ),
            "source_gt_captions": (
                record["source_gt_captions"]
            ),
            "config_name": config["name"],
            "method": config["method"],
            "parameters": config["parameters"],
            "output_path": str(output_path),
            "sha256": sha256_file(output_path),
        })

    if (
        record_number % 10 == 0
        or record_number == len(input_records)
    ):
        print(
            f"Completed inputs: "
            f"{record_number}/{len(input_records)} "
            f"| outputs: {len(output_records)}/"
            f"{expected_outputs} "
            f"| created: {created_count} "
            f"| reused: {reused_count}",
            flush=True,
        )

if len(output_records) != expected_outputs:
    raise RuntimeError(
        f"輸出紀錄數量錯誤："
        f"{len(output_records)}"
    )

payload = {
    "schema_version": "1.0",
    "experiment": (
        "SSS formal Medium 350 "
        "deterministic denoised images"
    ),
    "output_size": list(OUTPUT_SIZE),
    "summary": {
        "num_inputs": len(input_records),
        "num_configs": len(configs),
        "expected_outputs": expected_outputs,
        "actual_outputs": len(output_records),
        "created_this_run": created_count,
        "reused_this_run": reused_count,
    },
    "configs": configs,
    "records": output_records,
}

atomic_json_dump(
    payload,
    OUTPUT_MANIFEST,
)

print("Inputs:", len(input_records))
print("Configurations:", len(configs))
print("Output images:", len(output_records))
print("Created this run:", created_count)
print("Reused this run:", reused_count)
print("Manifest:", OUTPUT_MANIFEST)
print("SSS_FORMAL_MEDIUM_IMAGES_OK")
