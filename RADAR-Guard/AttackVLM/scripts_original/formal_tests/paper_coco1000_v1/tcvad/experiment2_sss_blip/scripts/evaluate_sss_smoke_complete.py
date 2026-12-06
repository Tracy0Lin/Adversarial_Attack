#!/usr/bin/env python3

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction"
)
SSS_ROOT = (
    PROJECT_ROOT
    / "formal_tests/paper_coco1000_v1/"
      "tcvad/experiment2_sss_blip"
)

MSS_CAPTION_JSON = (
    SSS_ROOT
    / "smoke/captions/sss_smoke_mss_21captions.json"
)
IQP_JSON = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_iqp_metrics.json"
)
SECURITY_JSON = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_security.json"
)

OUTPUT_JSON = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_complete.json"
)
OUTPUT_PER_IMAGE_CSV = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_complete_per_image.csv"
)
OUTPUT_SUMMARY_CSV = (
    SSS_ROOT
    / "smoke/metrics/sss_smoke_complete_summary.csv"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEXT_BATCH_SIZE = 128
IMAGE_BATCH_SIZE = 32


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


def clip01(value):
    return float(min(1.0, max(0.0, value)))


def normalized_rows(array):
    array = np.asarray(array, dtype=np.float64)
    norms = np.linalg.norm(
        array,
        axis=1,
        keepdims=True,
    )

    if np.any(norms <= 1e-12):
        raise RuntimeError("發現零向量。")

    return array / norms


def mean(records, field):
    return float(np.mean([
        record[field]
        for record in records
    ]))


with MSS_CAPTION_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    mss_payload = json.load(stream)

with IQP_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    iqp_payload = json.load(stream)

with SECURITY_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    security_payload = json.load(stream)

mss_records = mss_payload["records"]

iqp_map = {
    (
        record["image_id"],
        record["label"],
        record["config_name"],
    ): record
    for record in iqp_payload["records"]
}

security_map = {
    record["config_name"]: record
    for record in security_payload["summary"]
}

config_order = [
    record["config_name"]
    for record in security_payload["summary"]
]

clip_model, clip_preprocess = clip.load(
    "ViT-B/32",
    device=DEVICE,
    jit=False,
)
clip_model.eval()

unique_captions = sorted({
    caption
    for record in mss_records
    for caption in record["captions"]
})

text_embedding_map = {}

with torch.inference_mode():
    for start in range(
        0,
        len(unique_captions),
        TEXT_BATCH_SIZE,
    ):
        batch = unique_captions[
            start:start + TEXT_BATCH_SIZE
        ]

        tokens = clip.tokenize(
            batch,
            truncate=True,
        ).to(DEVICE)

        embeddings = (
            clip_model
            .encode_text(tokens)
            .float()
        )
        embeddings = embeddings / embeddings.norm(
            dim=-1,
            keepdim=True,
        )

        embeddings = embeddings.cpu().numpy()

        for caption, embedding in zip(
            batch,
            embeddings,
        ):
            text_embedding_map[caption] = embedding

image_paths = set()

for record in mss_records:
    key = (
        record["image_id"],
        record["label"],
        record["config_name"],
    )

    if key not in iqp_map:
        raise RuntimeError(
            f"找不到IQP紀錄：{key}"
        )

    image_paths.add(str(record["image_path"]))
    image_paths.add(
        str(iqp_map[key]["reference_path"])
    )

image_paths = sorted(image_paths)
image_embedding_map = {}

with torch.inference_mode():
    for start in range(
        0,
        len(image_paths),
        IMAGE_BATCH_SIZE,
    ):
        batch_paths = image_paths[
            start:start + IMAGE_BATCH_SIZE
        ]
        batch_tensors = []

        for path in batch_paths:
            with Image.open(path) as opened:
                batch_tensors.append(
                    clip_preprocess(
                        opened.convert("RGB")
                    )
                )

        image_batch = torch.stack(
            batch_tensors
        ).to(DEVICE)

        embeddings = (
            clip_model
            .encode_image(image_batch)
            .float()
        )
        embeddings = embeddings / embeddings.norm(
            dim=-1,
            keepdim=True,
        )

        embeddings = embeddings.cpu().numpy()

        for path, embedding in zip(
            batch_paths,
            embeddings,
        ):
            image_embedding_map[path] = embedding

complete_records = []

for record in mss_records:
    key = (
        record["image_id"],
        record["label"],
        record["config_name"],
    )
    iqp_record = iqp_map[key]

    caption_embeddings = np.stack([
        text_embedding_map[caption]
        for caption in record["captions"]
    ])

    unit_embeddings = normalized_rows(
        caption_embeddings
    )
    center = unit_embeddings.mean(axis=0)
    center_norm = np.linalg.norm(center)

    if center_norm <= 1e-12:
        raise RuntimeError(
            f"Caption中心為零：{key}"
        )

    unit_center = center / center_norm
    center_cosines = np.clip(
        unit_embeddings @ unit_center,
        -1.0,
        1.0,
    )

    mss = clip01(float(np.mean(center_cosines)))

    angular_distances = (
        np.arccos(center_cosines) / np.pi
    )
    d_center = float(
        np.mean(angular_distances)
    )

    output_path = str(record["image_path"])
    reference_path = str(
        iqp_record["reference_path"]
    )

    clip_similarity_raw = float(np.dot(
        image_embedding_map[output_path],
        image_embedding_map[reference_path],
    ))
    clip_similarity_term = clip01(
        clip_similarity_raw
    )

    sp = float(math.sqrt(
        clip_similarity_term * mss
    ))

    output_record = {
        "image_id": record["image_id"],
        "label": record["label"],
        "config_name": record["config_name"],
        "method": record["method"],
        "parameters": record["parameters"],
        "image_path": output_path,
        "reference_path": reference_path,
        "num_captions": len(record["captions"]),
        "mss": mss,
        "d_center": d_center,
        "clip_image_similarity_raw": (
            clip_similarity_raw
        ),
        "clip_image_similarity_term": (
            clip_similarity_term
        ),
        "sp": sp,
        "iqp": float(iqp_record["iqp"]),
        "ssim": float(iqp_record["ssim"]),
        "lpips": float(iqp_record["lpips"]),
        "brisque": float(iqp_record["brisque"]),
        "lapvar_ratio_raw": float(
            iqp_record["lapvar_ratio_raw"]
        ),
    }

    numeric_values = [
        output_record["mss"],
        output_record["d_center"],
        output_record[
            "clip_image_similarity_raw"
        ],
        output_record["sp"],
        output_record["iqp"],
    ]

    if not all(
        math.isfinite(value)
        for value in numeric_values
    ):
        raise RuntimeError(
            f"出現非有限值：{key}"
        )

    complete_records.append(output_record)

groups = defaultdict(list)

for record in complete_records:
    groups[record["config_name"]].append(record)

summary = []

for config_name in config_order:
    records = groups[config_name]
    clean_records = [
        record
        for record in records
        if record["label"] == "clean"
    ]
    mftt_records = [
        record
        for record in records
        if record["label"] == "mf_tt"
    ]

    if (
        len(clean_records) != 5
        or len(mftt_records) != 5
    ):
        raise RuntimeError(
            f"{config_name}配對數量錯誤。"
        )

    iqp_clean = mean(clean_records, "iqp")
    iqp_mftt = mean(mftt_records, "iqp")
    iqp_balanced = (
        iqp_clean + iqp_mftt
    ) / 2.0

    sp_clean = mean(clean_records, "sp")
    sp_mftt = mean(mftt_records, "sp")
    sp_balanced = (
        sp_clean + sp_mftt
    ) / 2.0

    security = security_map[config_name]
    delta_asr = float(
        security["delta_asr_term"]
    )

    sss = float((
        delta_asr
        * iqp_balanced
        * sp_balanced
    ) ** (1.0 / 3.0))

    summary.append({
        "config_name": config_name,
        "asr_after": float(
            security["asr_after"]
        ),
        "delta_asr": delta_asr,
        "iqp_clean": iqp_clean,
        "iqp_mftt": iqp_mftt,
        "iqp_balanced": iqp_balanced,
        "mss_clean": mean(
            clean_records,
            "mss",
        ),
        "mss_mftt": mean(
            mftt_records,
            "mss",
        ),
        "clip_similarity_clean": mean(
            clean_records,
            "clip_image_similarity_term",
        ),
        "clip_similarity_mftt": mean(
            mftt_records,
            "clip_image_similarity_term",
        ),
        "sp_clean": sp_clean,
        "sp_mftt": sp_mftt,
        "sp_balanced": sp_balanced,
        "sss": sss,
    })

ranked_summary = sorted(
    summary,
    key=lambda record: (
        record["sss"],
        record["iqp_balanced"],
    ),
    reverse=True,
)

for rank, record in enumerate(
    ranked_summary,
    start=1,
):
    record["rank"] = rank

summary_fields = [
    "rank",
    "config_name",
    "asr_after",
    "delta_asr",
    "iqp_clean",
    "iqp_mftt",
    "iqp_balanced",
    "mss_clean",
    "mss_mftt",
    "clip_similarity_clean",
    "clip_similarity_mftt",
    "sp_clean",
    "sp_mftt",
    "sp_balanced",
    "sss",
]

with OUTPUT_SUMMARY_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=summary_fields,
    )
    writer.writeheader()
    writer.writerows(ranked_summary)

per_image_fields = [
    "image_id",
    "label",
    "config_name",
    "method",
    "parameters",
    "image_path",
    "reference_path",
    "num_captions",
    "mss",
    "d_center",
    "clip_image_similarity_raw",
    "clip_image_similarity_term",
    "sp",
    "iqp",
    "ssim",
    "lpips",
    "brisque",
    "lapvar_ratio_raw",
]

with OUTPUT_PER_IMAGE_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=per_image_fields,
    )
    writer.writeheader()

    for record in complete_records:
        row = dict(record)
        row["parameters"] = json.dumps(
            row["parameters"],
            ensure_ascii=False,
            sort_keys=True,
        )
        writer.writerow(row)

payload = {
    "schema_version": "1.0",
    "experiment": "SSS complete smoke evaluation",
    "device": DEVICE,
    "definitions": {
        "mss": (
            "mean cosine similarity between each "
            "of 21 normalized caption embeddings "
            "and their normalized center"
        ),
        "sp": "sqrt(CLIP_image_similarity * MSS)",
        "sss": (
            "(DeltaASR * IQP_balanced * "
            "SP_balanced)^(1/3)"
        ),
    },
    "warning": (
        "Smoke ranking uses only five paired IDs. "
        "It validates the pipeline and is not a "
        "formal efficacy conclusion."
    ),
    "best_smoke_config": ranked_summary[0],
    "summary": ranked_summary,
    "records": complete_records,
}

atomic_json_dump(payload, OUTPUT_JSON)

print("Device:", DEVICE)
print("Unique captions:", len(unique_captions))
print("Image embeddings:", len(image_paths))
print("Complete records:", len(complete_records))
print()
print(
    "Rank,Config,ASR_after,DeltaASR,"
    "IQP,SP,MSS_clean,MSS_mftt,SSS"
)

for record in ranked_summary:
    print(
        record["rank"],
        record["config_name"],
        f'{record["asr_after"]:.4f}',
        f'{record["delta_asr"]:.4f}',
        f'{record["iqp_balanced"]:.6f}',
        f'{record["sp_balanced"]:.6f}',
        f'{record["mss_clean"]:.6f}',
        f'{record["mss_mftt"]:.6f}',
        f'{record["sss"]:.6f}',
        sep=",",
    )

print()
print(
    "Best smoke config:",
    ranked_summary[0]["config_name"],
)
print("Summary CSV:", OUTPUT_SUMMARY_CSV)
print("Per-image CSV:", OUTPUT_PER_IMAGE_CSV)
print("JSON:", OUTPUT_JSON)
print("SSS_COMPLETE_SMOKE_OK")
