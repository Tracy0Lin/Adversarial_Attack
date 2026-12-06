import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from pycocoevalcap.cider.cider import Cider


EXP_ROOT = Path(
    "/workspace/projects/couser/AttackVLM_Official_Reproduction/"
    "formal_tests/attackvlm_three_scenarios_v1/blip/experiment2_stress"
)
SSS_ROOT = EXP_ROOT / "tcvad/stage2_alone"

BEFORE_JSON = (
    EXP_ROOT
    / "tcvad/stage1/captions/"
      "blip_21captions_experiment2_1000pairs.json"
)
AFTER_JSON = (
    SSS_ROOT
    / "formal/stage2_alone/captions/"
      "sss_stage2_alone_all2000_21captions.json"
)
IQP_JSON = (
    SSS_ROOT
    / "formal/stage2_alone/metrics/"
      "sss_stage2_alone_all2000_iqp_metrics.json"
)

RESULT_DIR = SSS_ROOT / "formal/stage2_alone/results"
STATE_DIR = SSS_ROOT / "formal/stage2_alone/state"

TEXT_CACHE = (
    STATE_DIR / "stage2_alone_clip_text_embeddings.npz"
)
IMAGE_CACHE = (
    STATE_DIR / "stage2_alone_clip_image_embeddings.npz"
)

PER_IMAGE_CSV = (
    RESULT_DIR
    / "sss_stage2_alone_all2000_per_image.csv"
)
OUTPUT_JSON = (
    RESULT_DIR
    / "sss_stage2_alone_all2000_summary.json"
)

TARGET_THRESHOLD = 0.80
CIDER_DROP_THRESHOLD = 0.30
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


def record_key(record):
    return (
        str(record["image_id"]),
        str(record["label"]),
    )


def normalized(array):
    norm = np.linalg.norm(
        array,
        axis=-1,
        keepdims=True,
    )
    return array / np.maximum(norm, 1e-12)


def clipped01(value):
    return float(min(1.0, max(0.0, value)))


def before_captions(record):
    captions = [str(record["base_caption"]).strip()]

    for name in record["caption_order"]:
        if name == "base":
            continue

        captions.append(
            str(
                record["transform_captions"][name]
            ).strip()
        )

    return captions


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


def calculate_cider(records, caption_field):
    gts = {}
    res = {}
    ordered_keys = []

    for index, record in enumerate(records):
        ordered_keys.append(record_key(record))
        gts[index] = [
            str(text)
            for text in record["source_gt_captions"]
        ]
        res[index] = [
            str(record[caption_field]).strip()
        ]

    overall, scores = Cider().compute_score(gts, res)

    score_lookup = {
        key: float(score)
        for key, score in zip(
            ordered_keys,
            scores,
        )
    }

    return float(overall), score_lookup


with BEFORE_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    before_payload = json.load(stream)

with AFTER_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    after_payload = json.load(stream)

with IQP_JSON.open(
    "r",
    encoding="utf-8",
) as stream:
    iqp_payload = json.load(stream)

before_records = before_payload["records"]
after_records = after_payload["records"]
iqp_records = iqp_payload["records"]

if not (
    len(before_records)
    == len(after_records)
    == len(iqp_records)
    == 2000
):
    raise RuntimeError(
        "Before、After、IQP 數量不是 2000。"
    )

before_lookup = {
    record_key(record): record
    for record in before_records
}
iqp_lookup = {
    record_key(record): record
    for record in iqp_records
}

after_keys = {
    record_key(record)
    for record in after_records
}

if after_keys != set(before_lookup):
    raise RuntimeError(
        "Before 與 After 紀錄鍵不一致。"
    )

if after_keys != set(iqp_lookup):
    raise RuntimeError(
        "After 與 IQP 紀錄鍵不一致。"
    )

all_texts = set()
image_paths = set()

prepared_records = []

for after in after_records:
    key = record_key(after)
    before = before_lookup[key]

    before_list = before_captions(before)
    after_list = [
        str(text).strip()
        for text in after["captions"]
    ]

    if len(before_list) != 21:
        raise RuntimeError(
            f"{key} Before captions 不是 21。"
        )

    if len(after_list) != 21:
        raise RuntimeError(
            f"{key} After captions 不是 21。"
        )

    if any(not text for text in before_list + after_list):
        raise RuntimeError(
            f"{key} 存在空 Caption。"
        )

    target_caption = str(
        after["target_caption"]
    ).strip()

    all_texts.update(before_list)
    all_texts.update(after_list)
    all_texts.add(target_caption)

    image_paths.add(str(after["output_path"]))
    image_paths.add(
        str(after["clean_reference_path"])
    )

    item = dict(after)
    item["_before_captions"] = before_list
    item["_after_captions"] = after_list
    item["_before_base"] = before_list[0]
    item["_after_base"] = after_list[0]

    prepared_records.append(item)

unique_texts = sorted(all_texts)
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
    batches = []

    with torch.inference_mode():
        for start in range(
            0,
            len(unique_texts),
            TEXT_BATCH_SIZE,
        ):
            texts = unique_texts[
                start:start + TEXT_BATCH_SIZE
            ]

            tokens = clip.tokenize(
                texts,
                truncate=True,
            ).to(device)

            embeddings = model.encode_text(tokens).float()
            embeddings = embeddings / embeddings.norm(
                dim=-1,
                keepdim=True,
            )

            batches.append(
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
        batches,
        axis=0,
    ).astype(np.float32)

    cache_save(
        TEXT_CACHE,
        unique_texts,
        text_matrix,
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
    batches = []

    with torch.inference_mode():
        for start in range(
            0,
            len(unique_image_paths),
            IMAGE_BATCH_SIZE,
        ):
            paths = unique_image_paths[
                start:start + IMAGE_BATCH_SIZE
            ]

            tensors = []

            for path_string in paths:
                path = Path(path_string)

                if not path.exists():
                    raise FileNotFoundError(path)

                with Image.open(path) as opened:
                    tensors.append(
                        preprocess(
                            opened.convert("RGB")
                        )
                    )

            batch = torch.stack(tensors).to(device)

            embeddings = model.encode_image(batch).float()
            embeddings = embeddings / embeddings.norm(
                dim=-1,
                keepdim=True,
            )

            batches.append(
                embeddings.cpu().numpy()
            )

            completed = min(
                start + IMAGE_BATCH_SIZE,
                len(unique_image_paths),
            )

            if (
                completed % 320 == 0
                or completed
                == len(unique_image_paths)
            ):
                print(
                    f"Image embeddings: "
                    f"{completed}/"
                    f"{len(unique_image_paths)}",
                    flush=True,
                )

    image_matrix = np.concatenate(
        batches,
        axis=0,
    ).astype(np.float32)

    cache_save(
        IMAGE_CACHE,
        unique_image_paths,
        image_matrix,
    )

image_lookup = {
    path: image_matrix[index]
    for index, path in enumerate(
        unique_image_paths
    )
}

complete_records = []

for index, record in enumerate(
    prepared_records,
    start=1,
):
    key = record_key(record)
    iqp_record = iqp_lookup[key]

    before_list = record["_before_captions"]
    after_list = record["_after_captions"]

    before_embeddings = np.stack([
        text_lookup[text]
        for text in before_list
    ])
    after_embeddings = np.stack([
        text_lookup[text]
        for text in after_list
    ])

    before_center = normalized(
        before_embeddings.mean(
            axis=0,
            keepdims=True,
        )
    )[0]
    after_center = normalized(
        after_embeddings.mean(
            axis=0,
            keepdims=True,
        )
    )[0]

    mss_before = clipped01(float(
        np.mean(before_embeddings @ before_center)
    ))
    mss_after = clipped01(float(
        np.mean(after_embeddings @ after_center)
    ))

    before_base = record["_before_base"]
    after_base = record["_after_base"]
    target_caption = str(
        record["target_caption"]
    ).strip()

    caption_preservation = clipped01(float(
        text_lookup[before_base]
        @ text_lookup[after_base]
    ))

    target_similarity_before = float(
        text_lookup[before_base]
        @ text_lookup[target_caption]
    )
    target_similarity_after = float(
        text_lookup[after_base]
        @ text_lookup[target_caption]
    )

    output_path = str(record["output_path"])
    clean_reference_path = str(
        record["clean_reference_path"]
    )

    clip_image_similarity = clipped01(float(
        image_lookup[output_path]
        @ image_lookup[clean_reference_path]
    ))

    sp_after = float(math.sqrt(
        max(
            0.0,
            clip_image_similarity * mss_after,
        )
    ))

    complete = {
        "image_id": str(record["image_id"]),
        "fold": int(record["fold"]),
        "true_label": int(record["true_label"]),
        "label": str(record["label"]),
        "risk_score_T1": float(
            record["risk_score_T1"]
        ),
        "risk_level_T1": str(
            record["risk_level_T1"]
        ),
        "config_name": str(
            record["config_name"]
        ),
        "target_caption": target_caption,
        "before_base_caption": before_base,
        "after_base_caption": after_base,
        "caption_exactly_unchanged": (
            before_base == after_base
        ),
        "caption_preservation": caption_preservation,
        "mss_before": mss_before,
        "mss_after": mss_after,
        "clip_image_similarity":
            clip_image_similarity,
        "sp_after": sp_after,
        "iqp": float(iqp_record["iqp"]),
        "ssim": float(iqp_record["ssim"]),
        "lpips": float(iqp_record["lpips"]),
        "lapratio": float(
            iqp_record["lapratio"]
        ),
        "brisque": float(
            iqp_record["brisque"]
        ),
        "target_similarity_before":
            target_similarity_before,
        "target_similarity_after":
            target_similarity_after,
        "target_success_before_ge_0_80": bool(
            target_similarity_before
            >= TARGET_THRESHOLD
        ),
        "target_success_after_ge_0_80": bool(
            target_similarity_after
            >= TARGET_THRESHOLD
        ),
        "target_success_original_nucleus":
            record[
                "target_success_original_nucleus"
            ],
        "source_gt_captions":
            record["source_gt_captions"],
        "output_path": output_path,
        "clean_reference_path":
            clean_reference_path,
    }

    complete_records.append(complete)

    if index % 500 == 0:
        print(
            f"Combined records: {index}/2000",
            flush=True,
        )

for label in ["clean", "mf_tt"]:
    group = [
        record
        for record in complete_records
        if record["label"] == label
    ]

    before_overall, before_scores = (
        calculate_cider(
            group,
            "before_base_caption",
        )
    )
    after_overall, after_scores = (
        calculate_cider(
            group,
            "after_base_caption",
        )
    )

    print(
        f"{label} CIDEr before/after:",
        f"{before_overall:.6f}",
        f"{after_overall:.6f}",
        flush=True,
    )

    for record in group:
        key = record_key(record)

        cider_before = before_scores[key]
        cider_after = after_scores[key]

        if cider_before > 1e-12:
            cider_ratio = (
                cider_after / cider_before
            )
            severe_drop = (
                cider_ratio
                < CIDER_DROP_THRESHOLD
            )
        else:
            cider_ratio = None
            severe_drop = False

        record["cider_before"] = cider_before
        record["cider_after"] = cider_after
        record["cider_after_before_ratio"] = (
            cider_ratio
        )
        record[
            "severe_cider_drop_ratio_lt_0_30"
        ] = severe_drop

attack_records = [
    record
    for record in complete_records
    if record["label"] == "mf_tt"
]
clean_records = [
    record
    for record in complete_records
    if record["label"] == "clean"
]

transitions = Counter(
    (
        record["target_success_before_ge_0_80"],
        record["target_success_after_ge_0_80"],
    )
    for record in attack_records
)

asr_before = float(np.mean([
    record["target_success_before_ge_0_80"]
    for record in attack_records
]))
asr_after = float(np.mean([
    record["target_success_after_ge_0_80"]
    for record in attack_records
]))
delta_asr = clipped01(
    (asr_before - asr_after)
    / max(asr_before, 1e-12)
)

original_nucleus_asr = float(np.mean([
    bool(record["target_success_original_nucleus"])
    for record in attack_records
]))

def label_summary(records):
    return {
        "n": len(records),
        "iqp_mean": float(np.mean([
            record["iqp"] for record in records
        ])),
        "mss_before_mean": float(np.mean([
            record["mss_before"]
            for record in records
        ])),
        "mss_after_mean": float(np.mean([
            record["mss_after"]
            for record in records
        ])),
        "clip_image_similarity_mean":
            float(np.mean([
                record["clip_image_similarity"]
                for record in records
            ])),
        "sp_after_mean": float(np.mean([
            record["sp_after"]
            for record in records
        ])),
        "caption_preservation_mean":
            float(np.mean([
                record["caption_preservation"]
                for record in records
            ])),
        "caption_preservation_lt_0_80":
            int(sum(
                record["caption_preservation"] < 0.80
                for record in records
            )),
        "caption_exactly_unchanged":
            int(sum(
                record["caption_exactly_unchanged"]
                for record in records
            )),
        "cider_before_mean": float(np.mean([
            record["cider_before"]
            for record in records
        ])),
        "cider_after_mean": float(np.mean([
            record["cider_after"]
            for record in records
        ])),
        "severe_cider_drop_count":
            int(sum(
                record[
                    "severe_cider_drop_ratio_lt_0_30"
                ]
                for record in records
            )),
    }

summary = {
    "num_records": 2000,
    "num_clean": 1000,
    "num_mf_tt": 1000,
    "config": "bilateral_strong",
    "target_threshold": TARGET_THRESHOLD,
    "original_nucleus_asr": original_nucleus_asr,
    "deterministic_attack_evaluation": {
        "asr_before": asr_before,
        "asr_after": asr_after,
        "absolute_asr_drop":
            asr_before - asr_after,
        "relative_delta_asr": delta_asr,
        "success_to_success":
            transitions[(True, True)],
        "success_to_failure":
            transitions[(True, False)],
        "failure_to_success":
            transitions[(False, True)],
        "failure_to_failure":
            transitions[(False, False)],
    },
    "clean": label_summary(clean_records),
    "mf_tt": label_summary(attack_records),
    "interpretation_note": (
        "Stage 2 is a purification module, not a "
        "binary detector. Therefore attack transitions "
        "and clean degradation are reported separately "
        "instead of labeling them as a conventional "
        "detector confusion matrix."
    ),
}

fieldnames = [
    key
    for key in complete_records[0].keys()
    if key != "source_gt_captions"
]

with PER_IMAGE_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=fieldnames,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(complete_records)

atomic_json_dump(
    {
        "schema_version": "1.0",
        "experiment": (
            "SSS Stage-2-alone all-2000 "
            "complete evaluation"
        ),
        "summary": summary,
        "records": complete_records,
    },
    OUTPUT_JSON,
)

print("\n===== Stage 2 Alone 正式結果 =====")
print(
    "Original nucleus ASR:",
    f"{original_nucleus_asr:.4f}",
)
print(
    "Deterministic ASR before:",
    f"{asr_before:.4f}",
)
print(
    "Deterministic ASR after:",
    f"{asr_after:.4f}",
)
print(
    "Relative DeltaASR:",
    f"{delta_asr:.4f}",
)

print("\nAttack transitions:")
print(
    "成功 → 成功:",
    transitions[(True, True)],
)
print(
    "成功 → 失敗:",
    transitions[(True, False)],
)
print(
    "失敗 → 成功:",
    transitions[(False, True)],
)
print(
    "失敗 → 失敗:",
    transitions[(False, False)],
)

for label in ["clean", "mf_tt"]:
    values = summary[label]

    print(f"\n{label}:")
    print("IQP:", f"{values['iqp_mean']:.6f}")
    print(
        "MSS before/after:",
        f"{values['mss_before_mean']:.6f}",
        f"{values['mss_after_mean']:.6f}",
    )
    print(
        "SP after:",
        f"{values['sp_after_mean']:.6f}",
    )
    print(
        "Caption preservation:",
        f"{values['caption_preservation_mean']:.6f}",
    )
    print(
        "Caption preservation < 0.80:",
        values["caption_preservation_lt_0_80"],
    )
    print(
        "CIDEr before/after:",
        f"{values['cider_before_mean']:.6f}",
        f"{values['cider_after_mean']:.6f}",
    )
    print(
        "Severe CIDEr drops:",
        values["severe_cider_drop_count"],
    )

print("\nCSV:", PER_IMAGE_CSV)
print("JSON:", OUTPUT_JSON)
print("SSS_STAGE2_ALONE_COMPLETE_OK")
