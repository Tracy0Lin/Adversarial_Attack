#!/usr/bin/env python3

import json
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

TRANSFORM_MANIFEST = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_transform_manifest.json"
)
BASE_CAPTION_JSON = (
    SSS_ROOT
    / "smoke/captions/sss_smoke_blip_captions.json"
)
OUTPUT_JSON = (
    SSS_ROOT
    / "smoke/captions/sss_smoke_mss_21captions.json"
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
BATCH_SIZE = 10
SEED = 2026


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


def load_image(path):
    with Image.open(path) as opened:
        image = opened.convert("RGB")

    if image.size != OUTPUT_SIZE:
        image = image.resize(
            OUTPUT_SIZE,
            resample=Image.Resampling.BICUBIC,
        )

    return image


def build_transform_variants(image):
    variants = []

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

    if [name for name, _ in variants] != TRANSFORM_NAMES:
        raise RuntimeError("轉換順序不一致。")

    return variants


if not torch.cuda.is_available():
    raise RuntimeError("CUDA不可用，停止MSS Caption推論。")

device = "cuda"
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

with TRANSFORM_MANIFEST.open(
    "r",
    encoding="utf-8",
) as stream:
    transform_manifest = json.load(stream)

with BASE_CAPTION_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    base_payload = json.load(stream)

base_caption_map = {
    (
        record["image_id"],
        record["label"],
        record["config_name"],
    ): record["caption"]
    for record in base_payload["records"]
}

model, vis_processors, _ = load_model_and_preprocess(
    name="blip_caption",
    model_type="base_coco",
    is_eval=True,
    device=device,
)
model.eval()
vis_processor = vis_processors["eval"]

output_records = []

with torch.inference_mode():
    for record_number, record in enumerate(
        transform_manifest["records"],
        start=1,
    ):
        key = (
            record["image_id"],
            record["label"],
            record["config_name"],
        )

        if key not in base_caption_map:
            raise RuntimeError(
                f"找不到Base Caption：{key}"
            )

        image = load_image(record["output_path"])
        variants = build_transform_variants(image)

        transform_captions = []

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
                for _, variant_image in batch_variants
            ]).to(device)

            generated = model.generate({
                "image": batch_tensor
            })

            if len(generated) != len(batch_variants):
                raise RuntimeError(
                    f"BLIP輸出數量不一致：{key}"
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
                        vis_processor(variant_image)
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
                        f"空Caption：{key} "
                        f"{transform_name}"
                    )

                transform_captions.append(caption)

        captions = [
            base_caption_map[key]
        ] + transform_captions

        if len(captions) != 21:
            raise RuntimeError(
                f"Caption數量不是21：{key}"
            )

        output_records.append({
            "image_id": record["image_id"],
            "label": record["label"],
            "config_name": record["config_name"],
            "method": record["method"],
            "parameters": record["parameters"],
            "image_path": record["output_path"],
            "caption_order": CAPTION_ORDER,
            "captions": captions,
        })

        if (
            record_number % 10 == 0
            or record_number
            == len(transform_manifest["records"])
        ):
            print(
                f"Completed records: "
                f"{record_number}/"
                f"{len(transform_manifest['records'])}",
                flush=True,
            )

total_captions = sum(
    len(record["captions"])
    for record in output_records
)
empty_count = sum(
    not caption.strip()
    for record in output_records
    for caption in record["captions"]
)

if len(output_records) != 120:
    raise RuntimeError(
        f"紀錄數量錯誤：{len(output_records)}"
    )

if total_captions != 2520:
    raise RuntimeError(
        f"Caption總數錯誤：{total_captions}"
    )

if empty_count:
    raise RuntimeError(
        f"存在空Caption：{empty_count}"
    )

payload = {
    "schema_version": "1.0",
    "experiment": "SSS smoke MSS captions",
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
        "num_records": len(output_records),
        "captions_per_record": 21,
        "total_captions": total_captions,
        "empty_caption_count": empty_count,
    },
    "records": output_records,
}

atomic_json_dump(payload, OUTPUT_JSON)

print("GPU:", torch.cuda.get_device_name(0))
print("Records:", len(output_records))
print("Captions per record: 21")
print("Total captions:", total_captions)
print("Empty captions:", empty_count)
print("JSON:", OUTPUT_JSON)
print("SSS_SMOKE_MSS_CAPTIONS_OK")
