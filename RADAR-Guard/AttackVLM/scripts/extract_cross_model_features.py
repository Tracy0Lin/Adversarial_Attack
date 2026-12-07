#!/usr/bin/env python3
"""Extract historical four-angle TC-VAD features from GIT/ViT-GPT2 captions.

This portable entry uses the same CLIP text encoder and feature calculation as
the archived experiment, but its GPU outputs need comparison with saved runs.
"""

import argparse
import csv
import json
import os
from pathlib import Path

from generate_cross_model_captions import MODELS, ORDER, TRANSFORMS


FEATURE_NAMES = ["d_center", "d_iqr", "d_tail", "d_q95"]
GROUP_NAMES = {
    "features_all": ORDER,
    "features_rotation": ORDER[:11],
    "features_resize": ["base"] + TRANSFORMS[10:],
}
LEGACY_MODEL_NAMES = {
    "git": {"git_large_coco", "GIT-large-COCO"},
    "vitgpt2": {"vitgpt2", "ViT-GPT2"},
}


def read_captions(path, model, count):
    payload = json.loads(path.read_text(encoding="utf-8"))
    model_name = MODELS[model][2]
    caption_model = payload.get("caption_model")
    if isinstance(caption_model, dict):
        declared_model = caption_model.get("name")
    elif isinstance(caption_model, str):
        declared_model = caption_model
    else:
        declared_model = None
    if declared_model not in LEGACY_MODEL_NAMES[model] or (
            isinstance(caption_model, dict) and declared_model != model_name):
        raise ValueError("Caption model does not match --model")
    summary = payload.get("summary", {})
    for key, value in {"num_image_ids": count, "num_records": 2 * count,
                       "num_captions_per_record": 21,
                       "total_captions": 42 * count,
                       "empty_caption_count": 0}.items():
        if summary.get(key) != value:
            raise ValueError("Unexpected caption summary %s: %r" % (key, summary.get(key)))
    if payload.get("caption_order") != ORDER:
        raise ValueError("Unexpected caption order")
    records = payload.get("records", [])
    if len(records) != 2 * count:
        raise ValueError("Expected %d caption records" % (2 * count))
    pairs, lists = {}, []
    for record in records:
        image_id, label = str(record.get("image_id", "")), record.get("label")
        if not image_id or label not in ("clean", "mf_tt"):
            raise ValueError("Unknown image ID or label")
        key = (image_id, label)
        if key in pairs:
            raise ValueError("Repeated image/label: %r" % (key,))
        pairs[key] = record
        if record.get("caption_order") != ORDER:
            raise ValueError("Record caption order differs: %r" % (key,))
        transformed = record.get("transform_captions", {})
        if list(transformed) != TRANSFORMS:
            raise ValueError("Transform order differs: %r" % (key,))
        captions = [str(record.get("base_caption", "")).strip()]
        captions.extend(str(transformed[name]).strip() for name in TRANSFORMS)
        if any(not caption for caption in captions):
            raise ValueError("Empty caption: %r" % (key,))
        lists.append(captions)
    if len({key[0] for key in pairs}) != count or any(
            (image_id, label) not in pairs
            for image_id in {key[0] for key in pairs}
            for label in ("clean", "mf_tt")):
        raise ValueError("Clean and attack image IDs are not paired")
    if payload.get("paired_image_ids") != sorted({key[0] for key in pairs}):
        raise ValueError("Paired image ID list differs")
    return records, lists


def normalize_rows(array, np):
    array = np.asarray(array, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero CLIP embedding")
    return array / norms


def calculate_group_features(all_embeddings, selected_names, np):
    indices = [ORDER.index(name) for name in selected_names]
    unit_embeddings = normalize_rows(all_embeddings[indices], np)
    mean_embedding = unit_embeddings.mean(axis=0)
    center_norm = np.linalg.norm(mean_embedding)
    if center_norm <= 1e-12:
        raise ValueError("Zero caption center")
    unit_center = mean_embedding / center_norm
    cosine_values = unit_embeddings @ unit_center
    angular_distances = np.arccos(np.clip(cosine_values, -1.0, 1.0)) / np.pi
    if not np.all(np.isfinite(angular_distances)):
        raise ValueError("Nonfinite angular distance")
    q25, q50, q75, q90, q95 = np.quantile(
        angular_distances, [0.25, 0.5, 0.75, 0.9, 0.95], method="linear")
    features = {"d_center": float(np.mean(angular_distances)),
                "d_iqr": float(q75 - q25), "d_tail": float(q90 - q50),
                "d_q95": float(q95)}
    if any(not np.isfinite(value) or value < -1e-12 or value > 1 + 1e-12
           for value in features.values()):
        raise ValueError("Invalid angle feature")
    return {"caption_names": selected_names, "num_captions": len(selected_names),
            "features": features,
            "normalized_angular_distances": [float(value) for value in angular_distances],
            "distance_summary": {"min": float(np.min(angular_distances)),
                                 "q25": float(q25), "median": float(q50),
                                 "q75": float(q75), "q90": float(q90),
                                 "q95": float(q95), "max": float(np.max(angular_distances))}}


def encode_unique_captions(captions, device, batch_size, checkpoint, np):
    import clip
    import torch
    import torch.nn.functional as F

    torch.manual_seed(20260729)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.manual_seed_all(20260729)
    model, _ = clip.load(str(checkpoint) if checkpoint else "ViT-B/32",
                         device=device, jit=False)
    model.eval()
    result = {}
    with torch.inference_mode():
        for start in range(0, len(captions), batch_size):
            batch = captions[start:start + batch_size]
            tokens = clip.tokenize(batch, truncate=True).to(device)
            vectors = F.normalize(model.encode_text(tokens).float(), p=2, dim=-1)
            vectors = normalize_rows(vectors.cpu().numpy().astype(np.float64), np)
            result.update(zip(batch, vectors))
            print("CLIP text: %d/%d" % (start + len(batch), len(captions)), flush=True)
    return result


def describe(values, np):
    values = np.asarray(values, dtype=np.float64)
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
    return {"n": int(len(values)), "mean": float(np.mean(values)),
            "std_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "q25": float(q25), "median": float(median), "q75": float(q75),
            "max": float(np.max(values))}


def atomic_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temp, path)


def atomic_csv(rows, columns, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--clip-checkpoint", type=Path,
                        help="Local ViT-B/32 checkpoint; otherwise use clip.load's cache")
    parser.add_argument("--inspect-only", action="store_true",
                        help="Validate captions without importing CLIP/torch/numpy or writing")
    args = parser.parse_args()
    if args.count < 1 or args.batch_size < 1:
        parser.error("--count and --batch-size must be positive")
    records, caption_lists = read_captions(args.captions, args.model, args.count)
    print("Validated:", len(records), "records,", args.count, "pairs", flush=True)
    if args.inspect_only:
        print("CROSS_MODEL_CAPTIONS_VALIDATED")
        return
    if args.clip_checkpoint and not args.clip_checkpoint.is_file():
        raise ValueError("CLIP checkpoint missing: %s" % args.clip_checkpoint)

    import numpy as np
    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    unique = list(dict.fromkeys(text for captions in caption_lists for text in captions))
    vectors = encode_unique_captions(unique, device, args.batch_size, args.clip_checkpoint, np)
    if len(vectors) != len(unique):
        raise RuntimeError("Caption embedding count differs")

    display = MODELS[args.model][3]
    output_records, csv_rows = [], []
    for record, captions in zip(records, caption_lists):
        label = record["label"]
        groups = {name: calculate_group_features(
            np.stack([vectors[text] for text in captions]), selected, np)
            for name, selected in GROUP_NAMES.items()}
        item = {"image_id": str(record["image_id"]), "caption_model": display,
                "attack_type": "clean" if label == "clean" else "AttackVLM_MF-tt",
                "record_label": label,
                "attack_target_model": None if label == "clean" else display,
                "label": 0 if label == "clean" else 1,
                "source_path": record.get("source_path"), **groups}
        output_records.append(item)
        row = {key: item[key] for key in ("image_id", "caption_model", "attack_type",
                                         "attack_target_model", "label", "source_path")}
        if row["attack_target_model"] is None:
            row["attack_target_model"] = ""
        for group, prefix in (("features_all", ""), ("features_rotation", "rotation_"),
                              ("features_resize", "resize_")):
            row.update({prefix + name: groups[group]["features"][name]
                        for name in FEATURE_NAMES})
        csv_rows.append(row)

    feature_file = args.output_root / ("features/angular_features_%dpairs.json" % args.count)
    csv_file = args.output_root / ("features/angular_features_%dpairs.csv" % args.count)
    summary_file = args.output_root / ("features/angular_features_%dpairs_summary.json" % args.count)
    payload = {"schema_version": "1.0", "experiment": "TC-VAD Experiment 1 %s normalized angular features" % display,
               "caption_source": str(args.captions),
               "caption_model": {"name": MODELS[args.model][2], "model_type": MODELS[args.model][0]},
               "text_encoder": {"name": "OpenAI CLIP", "model": "ViT-B/32", "embedding_normalization": "L2"},
               "distance": {"name": "normalized_angular_distance", "formula": "arccos(clip(cosine,-1,1))/pi",
                            "range": [0.0, 1.0], "dtype_for_statistics": "float64"},
               "quantile_method": "linear", "feature_order": FEATURE_NAMES,
               "svm_input_group": "features_all",
               "group_definitions": {"features_all": "base + 10 rotation + 10 resize",
                                     "features_rotation": "base + 10 rotation; group-specific normalized center",
                                     "features_resize": "base + 10 resize; group-specific normalized center"},
               "summary": {"num_image_ids": args.count, "num_records": 2 * args.count,
                           "num_clean": args.count, "num_mf_tt": args.count,
                           "captions_encoded": 42 * args.count,
                           "unique_captions_encoded": len(unique)},
               "records": output_records}
    pairs = {(item["image_id"], item["record_label"]): item for item in output_records}
    distribution = {}
    for feature in FEATURE_NAMES:
        clean = [item["features_all"]["features"][feature]
                 for item in output_records if item["record_label"] == "clean"]
        attack = [item["features_all"]["features"][feature]
                  for item in output_records if item["record_label"] == "mf_tt"]
        differences = [pairs[image_id, "mf_tt"]["features_all"]["features"][feature] -
                       pairs[image_id, "clean"]["features_all"]["features"][feature]
                       for image_id in sorted({item["image_id"] for item in output_records})]
        greater = sum(value > 1e-12 for value in differences)
        lesser = sum(value < -1e-12 for value in differences)
        distribution[feature] = {"clean": describe(clean, np), "mf_tt": describe(attack, np),
                                 "paired_mf_tt_minus_clean": {
                                     **describe(differences, np), "mf_tt_greater_count": greater,
                                     "clean_greater_count": lesser,
                                     "equal_count": args.count - greater - lesser}}
    atomic_json(payload, feature_file)
    columns = ["image_id", "caption_model", "attack_type", "attack_target_model", "label",
               *FEATURE_NAMES, *("rotation_" + name for name in FEATURE_NAMES),
               *("resize_" + name for name in FEATURE_NAMES), "source_path"]
    atomic_csv(csv_rows, columns, csv_file)
    atomic_json({"experiment": "TC-VAD Experiment 1 %s feature distribution summary" % display,
                 "feature_source": str(feature_file), "feature_group": "features_all",
                 "feature_order": FEATURE_NAMES, "distribution": distribution}, summary_file)
    print("CROSS_MODEL_FEATURES_OK", feature_file, csv_file, summary_file)


if __name__ == "__main__":
    main()
