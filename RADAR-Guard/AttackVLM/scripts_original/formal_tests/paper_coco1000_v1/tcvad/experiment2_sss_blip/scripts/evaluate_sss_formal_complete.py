import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image


SSS_ROOT = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction/"
    "formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip"
)

CAPTION_JSON = (
    SSS_ROOT
    / "formal/calibration/captions/"
      "sss_formal_medium350_grid_21captions.json"
)
IQP_JSON = (
    SSS_ROOT
    / "formal/calibration/metrics/"
      "sss_formal_medium350_iqp_metrics.json"
)

RESULT_DIR = SSS_ROOT / "formal/calibration/results"
STATE_DIR = SSS_ROOT / "formal/calibration/state"

TEXT_CACHE = (
    STATE_DIR / "sss_formal_clip_text_embeddings.npz"
)
IMAGE_CACHE = (
    STATE_DIR / "sss_formal_clip_image_embeddings.npz"
)

PER_RECORD_CSV = (
    RESULT_DIR
    / "sss_formal_medium350_complete_per_record.csv"
)
RANKING_CSV = (
    RESULT_DIR
    / "sss_formal_medium350_fold_rankings.csv"
)
OOF_CSV = (
    RESULT_DIR
    / "sss_formal_medium350_oof_selected_records.csv"
)
OUTPUT_JSON = (
    RESULT_DIR
    / "sss_formal_medium350_complete.json"
)

TARGET_THRESHOLD = 0.80
TEXT_BATCH_SIZE = 256
IMAGE_BATCH_SIZE = 32

RESULT_DIR.mkdir(parents=True, exist_ok=True)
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


def normalized(array):
    norm = np.linalg.norm(
        array,
        axis=-1,
        keepdims=True,
    )
    return array / np.maximum(norm, 1e-12)


def clipped01(value):
    return float(min(1.0, max(0.0, value)))


def cache_load(path, expected_keys):
    if not path.exists():
        return None

    try:
        with np.load(path, allow_pickle=False) as payload:
            keys = payload["keys"].astype(str).tolist()
            embeddings = payload["embeddings"].astype(
                np.float32
            )

        if keys != expected_keys:
            return None

        if embeddings.shape != (
            len(keys),
            512,
        ):
            return None

        if not np.isfinite(embeddings).all():
            return None

        print("Reusing cache:", path, flush=True)
        return embeddings

    except Exception:
        return None


def cache_save(path, keys, embeddings):
    temporary = path.with_name(
        path.stem + ".tmp.npz"
    )
    np.savez_compressed(
        temporary,
        keys=np.asarray(keys, dtype=np.str_),
        embeddings=embeddings.astype(np.float32),
    )
    os.replace(temporary, path)


with CAPTION_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    caption_payload = json.load(stream)

with IQP_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    iqp_payload = json.load(stream)

caption_records = caption_payload["records"]
iqp_records = iqp_payload["records"]

if len(caption_records) != 4200:
    raise RuntimeError(
        f"Caption records 應為 4200，實際為 "
        f"{len(caption_records)}。"
    )

if len(iqp_records) != 4200:
    raise RuntimeError(
        f"IQP records 應為 4200，實際為 "
        f"{len(iqp_records)}。"
    )


def record_key(record):
    return (
        int(record["fold"]),
        str(record["image_id"]),
        str(record["label"]),
        str(record["config_name"]),
    )


iqp_lookup = {
    record_key(record): record
    for record in iqp_records
}

caption_keys = {
    record_key(record)
    for record in caption_records
}

if caption_keys != set(iqp_lookup):
    raise RuntimeError(
        "Caption 與 IQP 的紀錄鍵不一致。"
    )

all_texts = set()

for record in caption_records:
    captions = record["captions"]

    if len(captions) != 21:
        raise RuntimeError(
            f"{record_key(record)} captions 不是 21。"
        )

    if any(not str(text).strip() for text in captions):
        raise RuntimeError(
            f"{record_key(record)} 存在空 caption。"
        )

    all_texts.update(
        str(text).strip()
        for text in captions
    )
    all_texts.add(
        str(record["target_caption"]).strip()
    )

unique_texts = sorted(all_texts)

image_paths = set()

for record in caption_records:
    image_paths.add(str(record["output_path"]))
    image_paths.add(
        str(record["clean_reference_path"])
    )

unique_image_paths = sorted(image_paths)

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

print("Unique texts:", len(unique_texts), flush=True)
print(
    "Unique image paths:",
    len(unique_image_paths),
    flush=True,
)

model, preprocess = clip.load(
    "ViT-B/32",
    device=device,
    jit=False,
)
model.eval()

text_matrix = cache_load(
    TEXT_CACHE,
    unique_texts,
)

if text_matrix is None:
    text_batches = []
    started = time.time()

    with torch.inference_mode():
        for start in range(
            0,
            len(unique_texts),
            TEXT_BATCH_SIZE,
        ):
            batch_texts = unique_texts[
                start:start + TEXT_BATCH_SIZE
            ]

            tokens = clip.tokenize(
                batch_texts,
                truncate=True,
            ).to(device)

            embeddings = model.encode_text(tokens)
            embeddings = embeddings.float()
            embeddings = embeddings / embeddings.norm(
                dim=-1,
                keepdim=True,
            )

            text_batches.append(
                embeddings.cpu().numpy()
            )

            completed = min(
                start + TEXT_BATCH_SIZE,
                len(unique_texts),
            )

            print(
                f"Text embeddings: "
                f"{completed}/{len(unique_texts)}",
                flush=True,
            )

    text_matrix = np.concatenate(
        text_batches,
        axis=0,
    ).astype(np.float32)

    cache_save(
        TEXT_CACHE,
        unique_texts,
        text_matrix,
    )

    print(
        "Text embedding seconds:",
        round(time.time() - started, 2),
        flush=True,
    )

text_lookup = {
    text: text_matrix[index]
    for index, text in enumerate(unique_texts)
}

image_matrix = cache_load(
    IMAGE_CACHE,
    unique_image_paths,
)

if image_matrix is None:
    image_batches = []
    started = time.time()

    with torch.inference_mode():
        for start in range(
            0,
            len(unique_image_paths),
            IMAGE_BATCH_SIZE,
        ):
            batch_paths = unique_image_paths[
                start:start + IMAGE_BATCH_SIZE
            ]

            tensors = []

            for path_string in batch_paths:
                path = Path(path_string)

                if not path.exists():
                    raise FileNotFoundError(path)

                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                    tensors.append(preprocess(image))

            batch = torch.stack(tensors).to(device)

            embeddings = model.encode_image(batch)
            embeddings = embeddings.float()
            embeddings = embeddings / embeddings.norm(
                dim=-1,
                keepdim=True,
            )

            image_batches.append(
                embeddings.cpu().numpy()
            )

            completed = min(
                start + IMAGE_BATCH_SIZE,
                len(unique_image_paths),
            )

            if (
                completed % 320 == 0
                or completed == len(unique_image_paths)
            ):
                print(
                    f"Image embeddings: "
                    f"{completed}/"
                    f"{len(unique_image_paths)}",
                    flush=True,
                )

    image_matrix = np.concatenate(
        image_batches,
        axis=0,
    ).astype(np.float32)

    cache_save(
        IMAGE_CACHE,
        unique_image_paths,
        image_matrix,
    )

    print(
        "Image embedding seconds:",
        round(time.time() - started, 2),
        flush=True,
    )

image_lookup = {
    path: image_matrix[index]
    for index, path in enumerate(
        unique_image_paths
    )
}

complete_records = []

for index, record in enumerate(
    caption_records,
    start=1,
):
    key = record_key(record)
    iqp_record = iqp_lookup[key]

    captions = [
        str(text).strip()
        for text in record["captions"]
    ]
    base_caption = captions[0]
    target_caption = str(
        record["target_caption"]
    ).strip()

    caption_embeddings = np.stack([
        text_lookup[text]
        for text in captions
    ])

    center = normalized(
        caption_embeddings.mean(
            axis=0,
            keepdims=True,
        )
    )[0]

    mss = clipped01(
        float(
            np.mean(
                caption_embeddings @ center
            )
        )
    )

    target_similarity = float(
        text_lookup[base_caption]
        @ text_lookup[target_caption]
    )

    output_path = str(record["output_path"])
    reference_path = str(
        record["clean_reference_path"]
    )

    clip_similarity = clipped01(
        float(
            image_lookup[output_path]
            @ image_lookup[reference_path]
        )
    )

    sp = float(
        math.sqrt(
            max(0.0, clip_similarity * mss)
        )
    )

    result = {
        "image_id": str(record["image_id"]),
        "fold": int(record["fold"]),
        "true_label": int(record["true_label"]),
        "label": str(record["label"]),
        "risk_score_T1": float(
            record["risk_score_T1"]
        ),
        "config_name": str(
            record["config_name"]
        ),
        "method": str(record["method"]),
        "output_path": output_path,
        "clean_reference_path": reference_path,
        "target_caption": target_caption,
        "base_caption": base_caption,
        "target_similarity": target_similarity,
        "target_success_ge_0_80": bool(
            target_similarity >= TARGET_THRESHOLD
        ),
        "mss": mss,
        "clip_similarity": clip_similarity,
        "sp": sp,
        "iqp": float(iqp_record["iqp"]),
        "ssim": float(iqp_record["ssim"]),
        "lpips": float(iqp_record["lpips"]),
        "lapratio": float(
            iqp_record["lapratio"]
        ),
        "brisque": float(
            iqp_record["brisque"]
        ),
    }

    numeric_fields = [
        "target_similarity",
        "mss",
        "clip_similarity",
        "sp",
        "iqp",
    ]

    if any(
        not math.isfinite(float(result[field]))
        for field in numeric_fields
    ):
        raise RuntimeError(
            f"{key} 出現非有限數值。"
        )

    complete_records.append(result)

    if index % 500 == 0:
        print(
            f"Combined records: "
            f"{index}/4200",
            flush=True,
        )

config_order = list(dict.fromkeys(
    record["config_name"]
    for record in complete_records
))

fold_rankings = []
fold_selections = {}

for held_fold in range(1, 6):
    training_records = [
        record
        for record in complete_records
        if record["fold"] != held_fold
    ]

    identity_attacks = [
        record
        for record in training_records
        if (
            record["config_name"] == "identity"
            and record["label"] == "mf_tt"
        )
    ]

    if not identity_attacks:
        raise RuntimeError(
            f"Fold {held_fold} 沒有 identity attacks。"
        )

    asr_before = float(np.mean([
        record["target_success_ge_0_80"]
        for record in identity_attacks
    ]))

    if asr_before <= 0.0:
        raise RuntimeError(
            f"Fold {held_fold} ASR_before 為 0。"
        )

    current_rows = []

    for config_name in config_order:
        group = [
            record
            for record in training_records
            if record["config_name"] == config_name
        ]
        attack_group = [
            record
            for record in group
            if record["label"] == "mf_tt"
        ]
        clean_group = [
            record
            for record in group
            if record["label"] == "clean"
        ]

        asr_after = float(np.mean([
            record["target_success_ge_0_80"]
            for record in attack_group
        ]))

        delta_raw = (
            asr_before - asr_after
        ) / asr_before
        delta_asr = clipped01(delta_raw)

        iqp = float(np.mean([
            record["iqp"]
            for record in group
        ]))
        sp = float(np.mean([
            record["sp"]
            for record in group
        ]))

        sss = float(
            (
                max(0.0, delta_asr)
                * max(0.0, iqp)
                * max(0.0, sp)
            ) ** (1.0 / 3.0)
        )

        row = {
            "held_fold": held_fold,
            "config_name": config_name,
            "training_records": len(group),
            "training_clean": len(clean_group),
            "training_mf_tt": len(attack_group),
            "asr_before": asr_before,
            "asr_after": asr_after,
            "delta_asr_raw": delta_raw,
            "delta_asr": delta_asr,
            "iqp": iqp,
            "sp": sp,
            "mss_mean": float(np.mean([
                record["mss"]
                for record in group
            ])),
            "mss_clean": float(np.mean([
                record["mss"]
                for record in clean_group
            ])),
            "mss_mf_tt": float(np.mean([
                record["mss"]
                for record in attack_group
            ])),
            "clip_similarity_mean": float(
                np.mean([
                    record["clip_similarity"]
                    for record in group
                ])
            ),
            "target_similarity_after_mean": float(
                np.mean([
                    record["target_similarity"]
                    for record in attack_group
                ])
            ),
            "sss": sss,
        }

        current_rows.append(row)

    current_rows.sort(
        key=lambda row: (
            row["sss"],
            row["delta_asr"],
            row["iqp"],
            row["sp"],
        ),
        reverse=True,
    )

    for rank, row in enumerate(
        current_rows,
        start=1,
    ):
        row["rank"] = rank
        fold_rankings.append(row)

    candidates = [
        row
        for row in current_rows
        if row["config_name"] != "identity"
    ]

    selected = dict(candidates[0])
    fold_selections[str(held_fold)] = selected

selected_lookup = {
    int(fold): selection["config_name"]
    for fold, selection in fold_selections.items()
}

complete_lookup = {
    record_key(record): record
    for record in complete_records
}

input_keys = sorted({
    (
        record["fold"],
        record["image_id"],
        record["label"],
    )
    for record in complete_records
})

oof_records = []

for fold, image_id, label in input_keys:
    selected_config = selected_lookup[int(fold)]

    selected_record = complete_lookup[(
        int(fold),
        str(image_id),
        str(label),
        selected_config,
    )]

    oof_record = dict(selected_record)
    oof_record["selected_config"] = selected_config
    oof_record["selection_held_fold"] = int(fold)
    oof_records.append(oof_record)

oof_attacks = [
    record
    for record in oof_records
    if record["label"] == "mf_tt"
]
oof_clean = [
    record
    for record in oof_records
    if record["label"] == "clean"
]

identity_all_attacks = [
    record
    for record in complete_records
    if (
        record["config_name"] == "identity"
        and record["label"] == "mf_tt"
    )
]

oof_asr_before = float(np.mean([
    record["target_success_ge_0_80"]
    for record in identity_all_attacks
]))
oof_asr_after = float(np.mean([
    record["target_success_ge_0_80"]
    for record in oof_attacks
]))

oof_delta_asr = clipped01(
    (
        oof_asr_before - oof_asr_after
    ) / max(oof_asr_before, 1e-12)
)

per_record_fields = [
    "image_id",
    "fold",
    "true_label",
    "label",
    "risk_score_T1",
    "config_name",
    "method",
    "target_caption",
    "base_caption",
    "target_similarity",
    "target_success_ge_0_80",
    "mss",
    "clip_similarity",
    "sp",
    "iqp",
    "ssim",
    "lpips",
    "lapratio",
    "brisque",
    "output_path",
    "clean_reference_path",
]

with PER_RECORD_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=per_record_fields,
    )
    writer.writeheader()
    writer.writerows(complete_records)

ranking_fields = [
    "held_fold",
    "rank",
    "config_name",
    "training_records",
    "training_clean",
    "training_mf_tt",
    "asr_before",
    "asr_after",
    "delta_asr_raw",
    "delta_asr",
    "iqp",
    "sp",
    "mss_mean",
    "mss_clean",
    "mss_mf_tt",
    "clip_similarity_mean",
    "target_similarity_after_mean",
    "sss",
]

with RANKING_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=ranking_fields,
    )
    writer.writeheader()
    writer.writerows(fold_rankings)

oof_fields = per_record_fields + [
    "selected_config",
    "selection_held_fold",
]

with OOF_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=oof_fields,
    )
    writer.writeheader()
    writer.writerows(oof_records)

output_payload = {
    "schema_version": "1.0",
    "experiment": (
        "SSS formal Medium-350 complete "
        "Group-5-fold calibration"
    ),
    "target_success_threshold": TARGET_THRESHOLD,
    "protocol": {
        "selection": (
            "For each held-out fold, select the "
            "highest-SSS non-identity configuration "
            "using only the other four folds."
        ),
        "sss": (
            "(DeltaASR * IQP * SP) ** (1/3)"
        ),
        "sp": (
            "sqrt(CLIP image similarity * MSS)"
        ),
    },
    "summary": {
        "complete_grid_records": len(
            complete_records
        ),
        "oof_selected_records": len(oof_records),
        "oof_clean_records": len(oof_clean),
        "oof_mf_tt_records": len(oof_attacks),
        "oof_asr_before": oof_asr_before,
        "oof_asr_after": oof_asr_after,
        "oof_delta_asr": oof_delta_asr,
        "oof_iqp_mean": float(np.mean([
            record["iqp"]
            for record in oof_records
        ])),
        "oof_sp_mean": float(np.mean([
            record["sp"]
            for record in oof_records
        ])),
    },
    "fold_selections": fold_selections,
    "fold_rankings": fold_rankings,
}

atomic_json_dump(
    output_payload,
    OUTPUT_JSON,
)

print("\nFormal fold selections:")
for fold in range(1, 6):
    selection = fold_selections[str(fold)]
    print(
        f"Fold {fold}: "
        f"{selection['config_name']} | "
        f"SSS={selection['sss']:.6f} | "
        f"DeltaASR={selection['delta_asr']:.6f} | "
        f"IQP={selection['iqp']:.6f} | "
        f"SP={selection['sp']:.6f}"
    )

print("\nOOF Medium records:", len(oof_records))
print("OOF Medium clean:", len(oof_clean))
print("OOF Medium MF-tt:", len(oof_attacks))
print("OOF ASR before:", f"{oof_asr_before:.6f}")
print("OOF ASR after:", f"{oof_asr_after:.6f}")
print("OOF DeltaASR:", f"{oof_delta_asr:.6f}")
print("Per-record CSV:", PER_RECORD_CSV)
print("Ranking CSV:", RANKING_CSV)
print("OOF CSV:", OOF_CSV)
print("JSON:", OUTPUT_JSON)
print("SSS_FORMAL_MEDIUM_COMPLETE_OK")
