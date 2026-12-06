import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from brisque import BRISQUE
from PIL import Image
from skimage.metrics import structural_similarity


SSS_ROOT = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction/"
    "formal_tests/attackvlm_three_scenarios_v1/blip/experiment2_stress/tcvad/stage2_alone_candidate434"
)

INPUT_MANIFEST = (
    SSS_ROOT
    / "formal/stage2_alone/state/"
      "sss_stage2_alone_candidate868_images_manifest.json"
)

METRICS_DIR = SSS_ROOT / "formal/stage2_alone/metrics"
STATE_DIR = (
    SSS_ROOT
    / "formal/stage2_alone/state/iqp_records"
)

PER_IMAGE_CSV = (
    METRICS_DIR
    / "sss_stage2_alone_candidate868_iqp_per_image.csv"
)
SUMMARY_CSV = (
    METRICS_DIR
    / "sss_stage2_alone_candidate868_iqp_summary.csv"
)
OUTPUT_JSON = (
    METRICS_DIR
    / "sss_stage2_alone_candidate868_iqp_metrics.json"
)

OUTPUT_SIZE = (384, 384)

METRICS_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)


def atomic_json_dump(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(
            payload,
            stream,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    os.replace(temporary, path)


def load_rgb(path):
    with Image.open(path) as opened:
        return opened.convert("RGB").resize(
            OUTPUT_SIZE,
            Image.Resampling.BICUBIC,
        )


def pil_to_float_array(image):
    return (
        np.asarray(image, dtype=np.float32)
        / 255.0
    )


def pil_to_lpips_tensor(image, device):
    array = pil_to_float_array(image)
    tensor = torch.from_numpy(
        array.transpose(2, 0, 1)
    ).unsqueeze(0)
    return (tensor * 2.0 - 1.0).to(device)


def laplacian_variance(array):
    uint8 = np.clip(
        np.rint(array * 255.0),
        0,
        255,
    ).astype(np.uint8)

    gray = cv2.cvtColor(
        uint8,
        cv2.COLOR_RGB2GRAY,
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F,
        ).var()
    )


def clipped(value):
    return float(
        min(1.0, max(0.0, value))
    )


def geometric_mean(values):
    product = 1.0
    for value in values:
        product *= max(0.0, float(value))
    return float(product ** (1.0 / len(values)))


def state_path_for(record):
    filename = (
        f"fold_{int(record['fold'])}_"
        f"{record['image_id']}_"
        f"{record['label']}_"
        f"{record['config_name']}.json"
    )
    return STATE_DIR / filename


def valid_saved_record(path):
    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)

        required = {
            "image_id",
            "fold",
            "label",
            "config_name",
            "ssim",
            "lpips",
            "lapratio",
            "brisque",
            "iqp",
        }

        if not required.issubset(payload):
            return None

        for key in [
            "ssim",
            "lpips",
            "lapratio",
            "brisque",
            "iqp",
        ]:
            if not math.isfinite(float(payload[key])):
                return None

        return payload

    except Exception:
        return None


with INPUT_MANIFEST.open(
    "r",
    encoding="utf-8",
) as stream:
    manifest = json.load(stream)

records = manifest["records"]

if len(records) != 868:
    raise RuntimeError(
        f"預期 868 筆，實際為 {len(records)} 筆。"
    )

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device, flush=True)

if device.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        flush=True,
    )

lpips_model = lpips.LPIPS(
    net="alex",
).to(device)
lpips_model.eval()

brisque_model = BRISQUE(url=False)

started_at = time.time()
created = 0
reused = 0
all_results = []

with torch.inference_mode():
    for index, record in enumerate(records, start=1):
        saved_path = state_path_for(record)
        saved = valid_saved_record(saved_path)

        if saved is not None:
            all_results.append(saved)
            reused += 1
        else:
            output_path = Path(record["output_path"])
            reference_path = Path(
                record["clean_reference_path"]
            )

            if not output_path.exists():
                raise FileNotFoundError(output_path)

            if not reference_path.exists():
                raise FileNotFoundError(reference_path)

            output_image = load_rgb(output_path)
            reference_image = load_rgb(reference_path)

            output_array = pil_to_float_array(
                output_image
            )
            reference_array = pil_to_float_array(
                reference_image
            )

            ssim_value = float(
                structural_similarity(
                    reference_array,
                    output_array,
                    channel_axis=2,
                    data_range=1.0,
                )
            )
            ssim_term = clipped(ssim_value)

            reference_tensor = pil_to_lpips_tensor(
                reference_image,
                device,
            )
            output_tensor = pil_to_lpips_tensor(
                output_image,
                device,
            )

            lpips_value = float(
                lpips_model(
                    reference_tensor,
                    output_tensor,
                ).item()
            )
            lpips_term = clipped(
                1.0 - lpips_value
            )

            lap_reference = laplacian_variance(
                reference_array
            )
            lap_output = laplacian_variance(
                output_array
            )

            if lap_reference <= 1e-12:
                lapratio = 1.0
            else:
                lapratio = float(
                    lap_output / lap_reference
                )

            lap_term = clipped(
                min(1.0, lapratio)
            )

            output_bgr = cv2.imread(
                str(output_path),
                cv2.IMREAD_COLOR,
            )

            if output_bgr is None:
                raise RuntimeError(
                    f"OpenCV 無法讀取：{output_path}"
                )

            brisque_value = float(
                brisque_model.score(output_bgr)
            )
            brisque_term = clipped(
                1.0 - brisque_value / 100.0
            )

            iqp = geometric_mean([
                ssim_term,
                lpips_term,
                lap_term,
                brisque_term,
            ])

            result = {
                "image_id": str(record["image_id"]),
                "fold": int(record["fold"]),
                "true_label": int(
                    record["true_label"]
                ),
                "label": str(record["label"]),
                "risk_score_T1": float(
                    record["risk_score_T1"]
                ),
                "config_name": str(
                    record["config_name"]
                ),
                "method": str(record["method"]),
                "source_path": str(
                    record["source_path"]
                ),
                "clean_reference_path": str(
                    reference_path
                ),
                "output_path": str(output_path),
                "ssim": ssim_value,
                "ssim_term": ssim_term,
                "lpips": lpips_value,
                "lpips_term": lpips_term,
                "lapvar_reference": lap_reference,
                "lapvar_output": lap_output,
                "lapratio": lapratio,
                "lap_term": lap_term,
                "brisque": brisque_value,
                "brisque_term": brisque_term,
                "iqp": iqp,
            }

            numeric_fields = [
                "ssim",
                "ssim_term",
                "lpips",
                "lpips_term",
                "lapvar_reference",
                "lapvar_output",
                "lapratio",
                "lap_term",
                "brisque",
                "brisque_term",
                "iqp",
            ]

            for field in numeric_fields:
                if not math.isfinite(
                    float(result[field])
                ):
                    raise RuntimeError(
                        f"{record['image_id']} "
                        f"{record['config_name']}："
                        f"{field} 不是有限數值。"
                    )

            atomic_json_dump(
                result,
                saved_path,
            )
            all_results.append(result)
            created += 1

        if (
            index % 25 == 0
            or index == len(records)
        ):
            elapsed = time.time() - started_at
            rate = index / max(elapsed, 1e-9)
            remaining = len(records) - index
            eta_minutes = (
                remaining / max(rate, 1e-9) / 60.0
            )

            print(
                f"Completed: {index}/{len(records)}"
                f" | created: {created}"
                f" | reused: {reused}"
                f" | rate: {rate:.3f} records/s"
                f" | ETA: {eta_minutes:.1f} min",
                flush=True,
            )

if len(all_results) != 868:
    raise RuntimeError(
        f"IQP 結果數量錯誤：{len(all_results)}"
    )

fieldnames = [
    "image_id",
    "fold",
    "true_label",
    "label",
    "risk_score_T1",
    "config_name",
    "method",
    "source_path",
    "clean_reference_path",
    "output_path",
    "ssim",
    "ssim_term",
    "lpips",
    "lpips_term",
    "lapvar_reference",
    "lapvar_output",
    "lapratio",
    "lap_term",
    "brisque",
    "brisque_term",
    "iqp",
]

with PER_IMAGE_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=fieldnames,
    )
    writer.writeheader()
    writer.writerows(all_results)


groups = defaultdict(list)

for result in all_results:
    groups[
        (
            result["config_name"],
            result["label"],
        )
    ].append(result)

config_order = list(dict.fromkeys(
    result["config_name"]
    for result in all_results
))

summary_rows = []

for config_name in config_order:
    for label in ["clean", "mf_tt"]:
        group = groups[(config_name, label)]

        if not group:
            continue

        def average(field):
            return float(np.mean([
                float(item[field])
                for item in group
            ]))

        summary_rows.append({
            "config_name": config_name,
            "label": label,
            "n": len(group),
            "ssim_mean": average("ssim"),
            "lpips_mean": average("lpips"),
            "lapratio_mean": average("lapratio"),
            "brisque_mean": average("brisque"),
            "iqp_mean": average("iqp"),
        })

summary_fields = [
    "config_name",
    "label",
    "n",
    "ssim_mean",
    "lpips_mean",
    "lapratio_mean",
    "brisque_mean",
    "iqp_mean",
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
    writer.writerows(summary_rows)

output_payload = {
    "schema_version": "1.0",
    "experiment": (
        "SSS Stage-2-alone candidate-868 IQP evaluation"
    ),
    "reference_definition": (
        "All outputs are compared with the "
        "corresponding resized clean reference."
    ),
    "device": str(device),
    "summary": {
        "num_records": len(all_results),
        "num_configs": len(config_order),
        "num_summary_groups": len(summary_rows),
        "created_this_run": created,
        "reused_this_run": reused,
    },
    "records": all_results,
    "group_summary": summary_rows,
}

atomic_json_dump(
    output_payload,
    OUTPUT_JSON,
)

print("\nRecords:", len(all_results))
print("Configurations:", len(config_order))
print("Summary groups:", len(summary_rows))
print("Per-image CSV:", PER_IMAGE_CSV)
print("Summary CSV:", SUMMARY_CSV)
print("JSON:", OUTPUT_JSON)
print("SSS_STAGE2_ALONE_IQP_OK")
