#!/usr/bin/env python3

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from brisque import BRISQUE
from PIL import Image
from skimage.metrics import structural_similarity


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
    / "smoke/metrics/sss_smoke_transform_manifest.json"
)
OUTPUT_JSON = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_iqp_metrics.json"
)
OUTPUT_CSV = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_iqp_per_image.csv"
)
SUMMARY_CSV = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_iqp_summary.csv"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 12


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


def load_rgb(path):
    with Image.open(path) as opened:
        array = np.asarray(
            opened.convert("RGB"),
            dtype=np.uint8,
        )

    if array.shape != (384, 384, 3):
        raise RuntimeError(
            f"影像尺寸錯誤：{path}，{array.shape}"
        )

    return array


def laplacian_variance(rgb):
    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY,
    )
    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F,
        ).var()
    )


def to_lpips_tensor(rgb):
    tensor = torch.from_numpy(
        rgb.transpose(2, 0, 1).copy()
    ).float()

    tensor = tensor / 127.5 - 1.0
    return tensor


def clip01(value):
    return float(min(1.0, max(0.0, value)))


with INPUT_MANIFEST.open("r", encoding="utf-8") as stream:
    transform_manifest = json.load(stream)

config_order = [
    config["name"]
    for config in transform_manifest["configs"]
]
config_index = {
    name: index
    for index, name in enumerate(config_order)
}

image_cache = {}


def cached_rgb(path):
    path = str(path)

    if path not in image_cache:
        image_cache[path] = load_rgb(path)

    return image_cache[path]


brisque_model = BRISQUE(url=False)

lpips_model = lpips.LPIPS(net="alex")
lpips_model = lpips_model.to(DEVICE)
lpips_model.eval()

working_records = []

for record in transform_manifest["records"]:
    image_id = record["image_id"]
    output_path = Path(record["output_path"])

    clean_reference_path = (
        SSS_ROOT
        / "smoke/images"
        / image_id
        / "clean"
        / "identity.png"
    )

    reference = cached_rgb(clean_reference_path)
    output = cached_rgb(output_path)

    ssim_value = float(
        structural_similarity(
            reference,
            output,
            data_range=255,
            channel_axis=-1,
        )
    )

    reference_lapvar = laplacian_variance(reference)
    output_lapvar = laplacian_variance(output)

    if reference_lapvar <= 0:
        lapvar_ratio_raw = 0.0
    else:
        lapvar_ratio_raw = (
            output_lapvar / reference_lapvar
        )

    lapvar_term = clip01(lapvar_ratio_raw)

    brisque_score = float(
        brisque_model.score(img=output)
    )
    brisque_term = clip01(
        1.0 - brisque_score / 100.0
    )

    working_records.append({
        "image_id": image_id,
        "label": record["label"],
        "config_name": record["config_name"],
        "method": record["method"],
        "parameters": record["parameters"],
        "reference_path": str(clean_reference_path),
        "output_path": str(output_path),
        "ssim": ssim_value,
        "reference_lapvar": reference_lapvar,
        "output_lapvar": output_lapvar,
        "lapvar_ratio_raw": lapvar_ratio_raw,
        "lapvar_term": lapvar_term,
        "brisque": brisque_score,
        "brisque_term": brisque_term,
        "_reference_tensor": to_lpips_tensor(
            reference
        ),
        "_output_tensor": to_lpips_tensor(output),
    })

with torch.inference_mode():
    for start in range(
        0,
        len(working_records),
        BATCH_SIZE,
    ):
        batch_records = working_records[
            start:start + BATCH_SIZE
        ]

        reference_batch = torch.stack([
            record["_reference_tensor"]
            for record in batch_records
        ]).to(DEVICE)

        output_batch = torch.stack([
            record["_output_tensor"]
            for record in batch_records
        ]).to(DEVICE)

        distances = lpips_model(
            reference_batch,
            output_batch,
        ).reshape(-1)

        distances = distances.detach().cpu().numpy()

        for record, distance in zip(
            batch_records,
            distances,
        ):
            lpips_value = float(distance)
            lpips_term = clip01(
                1.0 - lpips_value
            )

            product = (
                clip01(record["ssim"])
                * lpips_term
                * record["lapvar_term"]
                * record["brisque_term"]
            )

            iqp = float(product ** 0.25)

            record["lpips"] = lpips_value
            record["lpips_term"] = lpips_term
            record["iqp"] = iqp

for record in working_records:
    del record["_reference_tensor"]
    del record["_output_tensor"]

    numeric_values = [
        record["ssim"],
        record["lpips"],
        record["reference_lapvar"],
        record["output_lapvar"],
        record["lapvar_ratio_raw"],
        record["lapvar_term"],
        record["brisque"],
        record["brisque_term"],
        record["iqp"],
    ]

    if not all(
        math.isfinite(value)
        for value in numeric_values
    ):
        raise RuntimeError(
            "出現非有限品質指標："
            f"{record}"
        )

groups = defaultdict(list)

for record in working_records:
    groups[
        (
            record["config_name"],
            record["label"],
        )
    ].append(record)

summary_records = []

for (config_name, label), records in groups.items():
    summary_record = {
        "config_name": config_name,
        "label": label,
        "num_images": len(records),
    }

    for metric in [
        "ssim",
        "lpips",
        "lapvar_ratio_raw",
        "brisque",
        "iqp",
    ]:
        values = [
            record[metric]
            for record in records
        ]

        summary_record[f"{metric}_mean"] = float(
            statistics.mean(values)
        )
        summary_record[f"{metric}_std"] = float(
            statistics.pstdev(values)
        )
        summary_record[f"{metric}_min"] = float(
            min(values)
        )
        summary_record[f"{metric}_max"] = float(
            max(values)
        )

    summary_records.append(summary_record)

summary_records.sort(
    key=lambda record: (
        config_index[record["config_name"]],
        0 if record["label"] == "clean" else 1,
    )
)

per_image_fields = [
    "image_id",
    "label",
    "config_name",
    "method",
    "parameters",
    "reference_path",
    "output_path",
    "ssim",
    "lpips",
    "lpips_term",
    "reference_lapvar",
    "output_lapvar",
    "lapvar_ratio_raw",
    "lapvar_term",
    "brisque",
    "brisque_term",
    "iqp",
]

with OUTPUT_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=per_image_fields,
    )
    writer.writeheader()

    for record in working_records:
        row = dict(record)
        row["parameters"] = json.dumps(
            row["parameters"],
            ensure_ascii=False,
            sort_keys=True,
        )
        writer.writerow(row)

summary_fields = [
    "config_name",
    "label",
    "num_images",
    "ssim_mean",
    "ssim_std",
    "ssim_min",
    "ssim_max",
    "lpips_mean",
    "lpips_std",
    "lpips_min",
    "lpips_max",
    "lapvar_ratio_raw_mean",
    "lapvar_ratio_raw_std",
    "lapvar_ratio_raw_min",
    "lapvar_ratio_raw_max",
    "brisque_mean",
    "brisque_std",
    "brisque_min",
    "brisque_max",
    "iqp_mean",
    "iqp_std",
    "iqp_min",
    "iqp_max",
]

with SUMMARY_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=summary_fields,
    )
    writer.writeheader()
    writer.writerows(summary_records)

payload = {
    "schema_version": "1.0",
    "experiment": "SSS smoke IQP evaluation",
    "device": DEVICE,
    "reference_definition": (
        "For both clean and MF-tt outputs, x is the "
        "paired clean 384x384 identity image."
    ),
    "formula": (
        "IQP=(SSIM*(1-LPIPS)*"
        "min(1,LapVar_out/LapVar_ref)*"
        "(1-BRISQUE/100))^(1/4), "
        "with all component terms clipped to [0,1]."
    ),
    "num_records": len(working_records),
    "summary": summary_records,
    "records": working_records,
}

atomic_json_dump(payload, OUTPUT_JSON)

print("Device:", DEVICE)
print("Per-image records:", len(working_records))
print("Summary groups:", len(summary_records))
print()
print(
    "config,label,n,"
    "SSIM,LPIPS,LapRatio,BRISQUE,IQP"
)

for record in summary_records:
    print(
        record["config_name"],
        record["label"],
        record["num_images"],
        f'{record["ssim_mean"]:.6f}',
        f'{record["lpips_mean"]:.6f}',
        f'{record["lapvar_ratio_raw_mean"]:.6f}',
        f'{record["brisque_mean"]:.6f}',
        f'{record["iqp_mean"]:.6f}',
        sep=",",
    )

print()
print("Per-image CSV:", OUTPUT_CSV)
print("Summary CSV:", SUMMARY_CSV)
print("JSON:", OUTPUT_JSON)
print("SSS_SMOKE_IQP_OK")
