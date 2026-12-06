#!/usr/bin/env python3

import json
import time
from pathlib import Path

import torch
from PIL import Image
from lavis.models import load_model_and_preprocess


PROJECT_ROOT = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction"
)
SSS_ROOT = (
    PROJECT_ROOT
    / "formal_tests/paper_coco1000_v1/"
      "tcvad/experiment2_sss_blip"
)

IMAGE_MANIFEST = (
    SSS_ROOT
    / "formal/calibration/state/"
      "sss_formal_medium350_images_manifest.json"
)
PER_RECORD_ROOT = (
    SSS_ROOT
    / "formal/calibration/captions/per_record"
)
COMBINED_OUTPUT = (
    SSS_ROOT
    / "formal/calibration/captions/"
      "sss_formal_medium350_grid_21captions.json"
)

OUTPUT_SIZE = (384, 384)
ROTATION_DEGREES = [
    -5, -4, -3, -2, -1,
    1, 2, 3, 4, 5,
]
RESCALE_FACTORS = [
    0.90, 0.92, 0.94, 0.96, 0.98,
    1.02, 1.04, 1.06, 1.08, 1.10,
]
BATCH_SIZE = 16
SEED = 2026


def rotation_name(degree):
    prefix = "p" if degree > 0 else "m"
    return f"rotate_{prefix}{abs(degree)}"


def rescale_name(scale):
    return (
        "rescale_"
        + f"{scale:.2f}".replace(".", "p")
    )


TRANSFORM_NAMES = [
    rotation_name(degree)
    for degree in ROTATION_DEGREES
] + [
    rescale_name(scale)
    for scale in RESCALE_FACTORS
]
CAPTION_ORDER = ["base"] + TRANSFORM_NAMES


def atomic_json_dump(payload, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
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


def result_path(record):
    return (
        PER_RECORD_ROOT
        / f'fold_{record["fold"]}'
        / record["image_id"]
        / record["label"]
        / f'{record["config_name"]}.json'
    )


def load_valid_result(path, expected):
    if not path.is_file():
        return None

    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)

        record = payload["record"]

        expected_fields = [
            "image_id",
            "fold",
            "label",
            "config_name",
            "output_path",
        ]

        for field in expected_fields:
            expected_value = expected[field]

            if record[field] != expected_value:
                return None

        if record["caption_order"] != CAPTION_ORDER:
            return None

        captions = record["captions"]

        if len(captions) != 21:
            return None

        if any(
            not str(caption).strip()
            for caption in captions
        ):
            return None

        return payload

    except Exception:
        return None


def load_image(path):
    with Image.open(path) as opened:
        image = opened.convert("RGB")

    if image.size != OUTPUT_SIZE:
        image = image.resize(
            OUTPUT_SIZE,
            resample=Image.Resampling.BICUBIC,
        )

    return image


def build_variants(image):
    variants = [("base", image.copy())]

    for degree in ROTATION_DEGREES:
        variants.append((
            rotation_name(degree),
            image.rotate(
                degree,
                resample=Image.Resampling.BICUBIC,
                expand=False,
                fillcolor=(0, 0, 0),
            ),
        ))

    for scale in RESCALE_FACTORS:
        new_width = max(
            1,
            round(OUTPUT_SIZE[0] * scale),
        )
        new_height = max(
            1,
            round(OUTPUT_SIZE[1] * scale),
        )

        transformed = image.resize(
            (new_width, new_height),
            resample=Image.Resampling.BICUBIC,
        ).resize(
            OUTPUT_SIZE,
            resample=Image.Resampling.BICUBIC,
        )

        variants.append((
            rescale_name(scale),
            transformed,
        ))

    if [
        name
        for name, _ in variants
    ] != CAPTION_ORDER:
        raise RuntimeError(
            "轉換順序不一致。"
        )

    return variants


with IMAGE_MANIFEST.open(
    "r",
    encoding="utf-8",
) as stream:
    image_manifest = json.load(stream)

input_records = image_manifest["records"]

if len(input_records) != 4200:
    raise RuntimeError(
        f"候選影像紀錄不是4200："
        f"{len(input_records)}"
    )

pending_records = []
valid_existing = 0

for record in input_records:
    path = result_path(record)

    if load_valid_result(path, record) is None:
        pending_records.append(record)
    else:
        valid_existing += 1

print("Expected records:", len(input_records))
print("Valid existing records:", valid_existing)
print("Pending records:", len(pending_records))
print("Expected total captions:", 4200 * 21)
print(flush=True)

if pending_records:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA不可用，停止正式Caption推論。"
        )

    device = "cuda"
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model, vis_processors, _ = (
        load_model_and_preprocess(
            name="blip_caption",
            model_type="base_coco",
            is_eval=True,
            device=device,
        )
    )
    model.eval()
    vis_processor = vis_processors["eval"]

    started_at = time.time()

    with torch.inference_mode():
        for pending_number, record in enumerate(
            pending_records,
            start=1,
        ):
            image = load_image(
                record["output_path"]
            )
            variants = build_variants(image)
            captions = []

            for start in range(
                0,
                len(variants),
                BATCH_SIZE,
            ):
                batch_variants = variants[
                    start:start + BATCH_SIZE
                ]

                batch_tensor = torch.stack([
                    vis_processor(variant_image)
                    for _, variant_image
                    in batch_variants
                ]).to(device)

                generated = model.generate({
                    "image": batch_tensor
                })

                if len(generated) != len(
                    batch_variants
                ):
                    raise RuntimeError(
                        "BLIP輸出數量不一致："
                        f"{record['image_id']} "
                        f"{record['label']} "
                        f"{record['config_name']}"
                    )

                for (
                    transform_name,
                    variant_image,
                ), caption in zip(
                    batch_variants,
                    generated,
                ):
                    caption = str(caption).strip()

                    if not caption:
                        retry_tensor = (
                            vis_processor(
                                variant_image
                            )
                            .unsqueeze(0)
                            .to(device)
                        )
                        retry = model.generate({
                            "image": retry_tensor
                        })
                        caption = (
                            str(retry[0]).strip()
                            if retry else ""
                        )

                    if not caption:
                        raise RuntimeError(
                            "空Caption："
                            f"{record['image_id']} "
                            f"{record['label']} "
                            f"{record['config_name']} "
                            f"{transform_name}"
                        )

                    captions.append(caption)

            if len(captions) != 21:
                raise RuntimeError(
                    f"Caption數量錯誤："
                    f"{len(captions)}"
                )

            output_record = dict(record)
            output_record["caption_order"] = (
                CAPTION_ORDER
            )
            output_record["captions"] = captions

            payload = {
                "schema_version": "1.0",
                "record": output_record,
            }

            atomic_json_dump(
                payload,
                result_path(record),
            )

            if (
                pending_number % 10 == 0
                or pending_number
                == len(pending_records)
            ):
                elapsed = time.time() - started_at
                rate = pending_number / max(
                    elapsed,
                    1e-9,
                )
                remaining = (
                    len(pending_records)
                    - pending_number
                )
                eta_seconds = remaining / max(
                    rate,
                    1e-9,
                )

                print(
                    f"Completed pending: "
                    f"{pending_number}/"
                    f"{len(pending_records)} "
                    f"| total valid: "
                    f"{valid_existing + pending_number}"
                    f"/4200 "
                    f"| rate: {rate:.3f} "
                    f"records/s "
                    f"| ETA: "
                    f"{eta_seconds / 60:.1f} min",
                    flush=True,
                )

combined_records = []
empty_count = 0

for record in input_records:
    path = result_path(record)
    payload = load_valid_result(
        path,
        record,
    )

    if payload is None:
        raise RuntimeError(
            f"正式Caption結果缺失：{path}"
        )

    result = payload["record"]
    combined_records.append(result)

    empty_count += sum(
        not str(caption).strip()
        for caption in result["captions"]
    )

total_captions = sum(
    len(record["captions"])
    for record in combined_records
)

if len(combined_records) != 4200:
    raise RuntimeError(
        f"合併紀錄不是4200："
        f"{len(combined_records)}"
    )

if total_captions != 88200:
    raise RuntimeError(
        f"合併Caption不是88200："
        f"{total_captions}"
    )

if empty_count:
    raise RuntimeError(
        f"存在空Caption：{empty_count}"
    )

combined_payload = {
    "schema_version": "1.0",
    "experiment": (
        "SSS formal Medium 350 "
        "SS-A grid 21 captions"
    ),
    "caption_model": {
        "name": "blip_caption",
        "model_type": "base_coco",
        "decoding": (
            "LAVIS default deterministic "
            "beam decoding"
        ),
    },
    "output_size": list(OUTPUT_SIZE),
    "rotation_degrees": ROTATION_DEGREES,
    "rescale_factors": RESCALE_FACTORS,
    "caption_order": CAPTION_ORDER,
    "summary": {
        "num_records": len(combined_records),
        "captions_per_record": 21,
        "total_captions": total_captions,
        "empty_caption_count": empty_count,
    },
    "records": combined_records,
}

atomic_json_dump(
    combined_payload,
    COMBINED_OUTPUT,
)

print()
print("GPU:", torch.cuda.get_device_name(0))
print("Records:", len(combined_records))
print("Captions per record: 21")
print("Total captions:", total_captions)
print("Empty captions:", empty_count)
print("Combined output:", COMBINED_OUTPUT)
print("SSS_FORMAL_MEDIUM_CAPTIONS_OK")
