#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter


OUTPUT_SIZE = (384, 384)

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
    / "manifests/sss_smoke5_medium_success_manifest.json"
)
OUTPUT_ROOT = SSS_ROOT / "smoke/images"
OUTPUT_MANIFEST = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_transform_manifest.json"
)

CONFIGS = [
    {
        "name": "identity",
        "method": "identity",
        "parameters": {},
    },
    {
        "name": "gaussian_sigma_0p5",
        "method": "gaussian",
        "parameters": {"sigma": 0.5},
    },
    {
        "name": "gaussian_sigma_1p0",
        "method": "gaussian",
        "parameters": {"sigma": 1.0},
    },
    {
        "name": "gaussian_sigma_1p5",
        "method": "gaussian",
        "parameters": {"sigma": 1.5},
    },
    {
        "name": "median_k3",
        "method": "median",
        "parameters": {"kernel_size": 3},
    },
    {
        "name": "median_k5",
        "method": "median",
        "parameters": {"kernel_size": 5},
    },
    {
        "name": "bilateral_weak",
        "method": "bilateral",
        "parameters": {
            "diameter": 3,
            "sigma_color": 15.0,
            "sigma_space": 3.0,
        },
    },
    {
        "name": "bilateral_medium",
        "method": "bilateral",
        "parameters": {
            "diameter": 5,
            "sigma_color": 30.0,
            "sigma_space": 5.0,
        },
    },
    {
        "name": "bilateral_strong",
        "method": "bilateral",
        "parameters": {
            "diameter": 7,
            "sigma_color": 50.0,
            "sigma_space": 7.0,
        },
    },
    {
        "name": "fft_cutoff_0p95",
        "method": "fft_lowpass",
        "parameters": {"cutoff_ratio": 0.95},
    },
    {
        "name": "fft_cutoff_0p85",
        "method": "fft_lowpass",
        "parameters": {"cutoff_ratio": 0.85},
    },
    {
        "name": "fft_cutoff_0p70",
        "method": "fft_lowpass",
        "parameters": {"cutoff_ratio": 0.70},
    },
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json_dump(payload, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
    array = np.asarray(image, dtype=np.float32)
    height, width, _ = array.shape

    center_y = height // 2
    center_x = width // 2

    yy, xx = np.ogrid[:height, :width]
    distance = np.sqrt(
        (yy - center_y) ** 2
        + (xx - center_x) ** 2
    )

    nyquist_radius = min(height, width) / 2.0
    cutoff_radius = float(cutoff_ratio) * nyquist_radius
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

    return Image.fromarray(output, mode="RGB")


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
        kernel_size = int(parameters["kernel_size"])

        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f"Median kernel必須是大於等於3的奇數："
                f"{kernel_size}"
            )

        output = image.filter(
            ImageFilter.MedianFilter(size=kernel_size)
        )

    elif method == "bilateral":
        rgb = np.asarray(image, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        filtered_bgr = cv2.bilateralFilter(
            bgr,
            d=int(parameters["diameter"]),
            sigmaColor=float(parameters["sigma_color"]),
            sigmaSpace=float(parameters["sigma_space"]),
            borderType=cv2.BORDER_REFLECT_101,
        )

        filtered_rgb = cv2.cvtColor(
            filtered_bgr,
            cv2.COLOR_BGR2RGB,
        )
        output = Image.fromarray(filtered_rgb, mode="RGB")

    elif method == "fft_lowpass":
        output = apply_fft_lowpass(
            image,
            cutoff_ratio=float(
                parameters["cutoff_ratio"]
            ),
        )

    else:
        raise ValueError(f"未知去雜訊方法：{method}")

    if output.mode != "RGB":
        output = output.convert("RGB")

    if output.size != OUTPUT_SIZE:
        raise RuntimeError(
            f"輸出尺寸錯誤：{output.size}"
        )

    return output


with INPUT_MANIFEST.open("r", encoding="utf-8") as stream:
    input_manifest = json.load(stream)

records = []
reproducibility_failures = []

for sample in input_manifest["records"]:
    image_id = sample["image_id"]

    for label, path_key in [
        ("clean", "clean_path"),
        ("mf_tt", "mf_tt_path"),
    ]:
        source_path = Path(sample[path_key])
        base_image = load_base_image(source_path)

        for config in CONFIGS:
            first = apply_config(base_image, config)
            second = apply_config(base_image, config)

            first_array = np.asarray(first, dtype=np.uint8)
            second_array = np.asarray(second, dtype=np.uint8)

            reproducible = np.array_equal(
                first_array,
                second_array,
            )

            if not reproducible:
                reproducibility_failures.append({
                    "image_id": image_id,
                    "label": label,
                    "config": config["name"],
                })

            output_path = (
                OUTPUT_ROOT
                / image_id
                / label
                / f'{config["name"]}.png'
            )
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            first.save(
                output_path,
                format="PNG",
                optimize=False,
            )

            with Image.open(output_path) as saved:
                saved_array = np.asarray(
                    saved.convert("RGB"),
                    dtype=np.uint8,
                )

            if not np.array_equal(
                first_array,
                saved_array,
            ):
                raise RuntimeError(
                    f"PNG保存後像素不一致：{output_path}"
                )

            records.append({
                "image_id": image_id,
                "label": label,
                "source_path": str(source_path),
                "config_name": config["name"],
                "method": config["method"],
                "parameters": config["parameters"],
                "output_path": str(output_path),
                "width": first.width,
                "height": first.height,
                "mode": first.mode,
                "pixel_min": int(first_array.min()),
                "pixel_max": int(first_array.max()),
                "sha256": sha256_file(output_path),
                "reproducible": reproducible,
            })

summary = {
    "num_image_ids": len(input_manifest["records"]),
    "num_input_images": (
        len(input_manifest["records"]) * 2
    ),
    "num_configs": len(CONFIGS),
    "expected_output_images": (
        len(input_manifest["records"])
        * 2
        * len(CONFIGS)
    ),
    "actual_output_images": len(records),
    "reproducibility_failure_count": len(
        reproducibility_failures
    ),
    "all_rgb": all(
        record["mode"] == "RGB"
        for record in records
    ),
    "all_384x384": all(
        record["width"] == 384
        and record["height"] == 384
        for record in records
    ),
}

if summary["actual_output_images"] != 120:
    raise RuntimeError(
        f"輸出數量錯誤：{summary}"
    )

if reproducibility_failures:
    raise RuntimeError(
        "發現非確定性輸出："
        f"{reproducibility_failures}"
    )

if not summary["all_rgb"]:
    raise RuntimeError("存在非RGB影像。")

if not summary["all_384x384"]:
    raise RuntimeError("存在非384×384影像。")

payload = {
    "schema_version": "1.0",
    "experiment": "SSS deterministic denoiser smoke test",
    "note": (
        "These are smoke-test configurations, "
        "not the final formal theta search grid."
    ),
    "output_size": list(OUTPUT_SIZE),
    "configs": CONFIGS,
    "summary": summary,
    "reproducibility_failures": (
        reproducibility_failures
    ),
    "records": records,
}

atomic_json_dump(payload, OUTPUT_MANIFEST)

print("Image IDs:", summary["num_image_ids"])
print("Input images:", summary["num_input_images"])
print("Configurations:", summary["num_configs"])
print("Output images:", summary["actual_output_images"])
print("All RGB:", summary["all_rgb"])
print("All 384x384:", summary["all_384x384"])
print(
    "Reproducibility failures:",
    summary["reproducibility_failure_count"],
)
print("Output manifest:", OUTPUT_MANIFEST)
print("SSS_DENOISER_SMOKE_OK")
