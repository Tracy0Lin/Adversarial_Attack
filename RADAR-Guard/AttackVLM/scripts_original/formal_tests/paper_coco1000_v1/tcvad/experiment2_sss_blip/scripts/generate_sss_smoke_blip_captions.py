#!/usr/bin/env python3

import csv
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
SAMPLE_MANIFEST = (
    SSS_ROOT
    / "manifests/sss_smoke5_medium_success_manifest.json"
)
OUTPUT_JSON = (
    SSS_ROOT
    / "smoke/captions/sss_smoke_blip_captions.json"
)
OUTPUT_CSV = (
    SSS_ROOT
    / "smoke/captions/sss_smoke_blip_captions.csv"
)

BATCH_SIZE = 12
SEED = 2026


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


if not torch.cuda.is_available():
    raise RuntimeError("CUDA目前不可用，停止BLIP推論。")

device = "cuda"
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

with TRANSFORM_MANIFEST.open(
    "r",
    encoding="utf-8",
) as stream:
    transform_manifest = json.load(stream)

with SAMPLE_MANIFEST.open(
    "r",
    encoding="utf-8",
) as stream:
    sample_manifest = json.load(stream)

samples = {
    record["image_id"]: record
    for record in sample_manifest["records"]
}

input_records = transform_manifest["records"]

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
    for start in range(
        0,
        len(input_records),
        BATCH_SIZE,
    ):
        batch_records = input_records[
            start:start + BATCH_SIZE
        ]

        images = []

        for record in batch_records:
            with Image.open(record["output_path"]) as opened:
                image = opened.convert("RGB")
                images.append(
                    vis_processor(image)
                )

        batch_tensor = torch.stack(images).to(device)

        generated = model.generate({
            "image": batch_tensor
        })

        if len(generated) != len(batch_records):
            raise RuntimeError(
                "BLIP輸出數量與輸入數量不一致。"
            )

        for record, caption in zip(
            batch_records,
            generated,
        ):
            caption = str(caption).strip()

            if not caption:
                with Image.open(
                    record["output_path"]
                ) as opened:
                    retry_tensor = (
                        vis_processor(
                            opened.convert("RGB")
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

            sample = samples[record["image_id"]]

            output_records.append({
                "image_id": record["image_id"],
                "fold": sample["fold"],
                "label": record["label"],
                "config_name": record["config_name"],
                "method": record["method"],
                "parameters": record["parameters"],
                "image_path": record["output_path"],
                "caption": caption,
                "target_caption": (
                    sample["target_caption"]
                ),
                "source_gt_captions": (
                    sample["source_gt_captions"]
                ),
                "mftt_target_similarity_before": (
                    sample[
                        "mftt_target_similarity_before"
                    ]
                ),
            })

        print(
            f"Completed: "
            f"{min(start + BATCH_SIZE, len(input_records))}"
            f"/{len(input_records)}",
            flush=True,
        )

empty_count = sum(
    not record["caption"]
    for record in output_records
)

if len(output_records) != 120:
    raise RuntimeError(
        f"Caption數量錯誤：{len(output_records)}"
    )

if empty_count:
    raise RuntimeError(
        f"存在空Caption：{empty_count}"
    )

payload = {
    "schema_version": "1.0",
    "experiment": "SSS smoke BLIP captions",
    "caption_model": {
        "name": "blip_caption",
        "model_type": "base_coco",
        "decoding": (
            "LAVIS default deterministic "
            "beam decoding"
        ),
    },
    "seed": SEED,
    "num_records": len(output_records),
    "empty_caption_count": empty_count,
    "records": output_records,
}

atomic_json_dump(payload, OUTPUT_JSON)

csv_fields = [
    "image_id",
    "fold",
    "label",
    "config_name",
    "method",
    "parameters",
    "image_path",
    "caption",
    "target_caption",
    "mftt_target_similarity_before",
]

with OUTPUT_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=csv_fields,
    )
    writer.writeheader()

    for record in output_records:
        row = {
            key: record[key]
            for key in csv_fields
        }
        row["parameters"] = json.dumps(
            row["parameters"],
            ensure_ascii=False,
            sort_keys=True,
        )
        writer.writerow(row)

print("GPU:", torch.cuda.get_device_name(0))
print("Caption records:", len(output_records))
print("Empty captions:", empty_count)
print("JSON:", OUTPUT_JSON)
print("CSV:", OUTPUT_CSV)
print("SSS_SMOKE_BLIP_CAPTIONS_OK")
