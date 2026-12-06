#!/usr/bin/env python3
"""Batch score GIT/ViT-GPT2 angle features using a verified deployment SVM.

This is deployment inference; its counts must not be reported as held-out OOF
performance or as the outcome of the second-stage repair.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path


FEATURE_ORDER = ["d_center", "d_iqr", "d_tail", "d_q95"]
CAPTION_NAMES = {"git": "git_large_coco", "vitgpt2": "vitgpt2"}


def read_features(path, model, count):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("feature_order") != FEATURE_ORDER:
        raise ValueError("Feature order differs from the deployed classifier")
    if payload.get("caption_model", {}).get("name") != CAPTION_NAMES[model]:
        raise ValueError("Feature caption model differs from --model")
    records = payload.get("records", [])
    if len(records) != 2 * count:
        raise ValueError("Expected %d paired feature records" % (2 * count))
    features, pairs = [], set()
    for item in records:
        image_id, label = str(item.get("image_id", "")), item.get("record_label")
        if not image_id or label not in ("clean", "mf_tt"):
            raise ValueError("Invalid image ID or record label")
        key = (image_id, label)
        if key in pairs:
            raise ValueError("Repeated feature pair %r" % (key,))
        pairs.add(key)
        if item.get("label") != (0 if label == "clean" else 1):
            raise ValueError("Positive class must be MF-tt")
        vector = item.get("features_all", {}).get("features", {})
        if list(vector) != FEATURE_ORDER:
            raise ValueError("Four angle features are missing or out of order")
        values = [float(vector[name]) for name in FEATURE_ORDER]
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
            raise ValueError("Four angle features must be finite and in [0,1]")
        features.append(values)
    ids = {image_id for image_id, _ in pairs}
    if len(ids) != count or any(
            (image_id, label) not in pairs for image_id in ids for label in ("clean", "mf_tt")):
        raise ValueError("Expected matched clean and MF-tt features")
    return records, features


def verified_deployment(path, model, scenario):
    manifest = path.with_name("manifest.json")
    if not path.is_file() or not manifest.is_file():
        raise ValueError("Deployment model or adjacent manifest is missing")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if (metadata.get("caption_model") != model or metadata.get("scenario") != scenario or
            metadata.get("purpose") != "deployment_full_training" or
            metadata.get("feature_order") != FEATURE_ORDER):
        raise ValueError("Manifest model, scenario, purpose or features do not match")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != metadata.get("deployment_joblib_sha256"):
        raise ValueError("Deployment model checksum differs from manifest")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "runtime/blip"))
    from integration.detector import load_detector

    artifact = load_detector(path)
    if (artifact.get("caption_model") != model or artifact.get("scenario") != scenario or
            artifact.get("purpose") != "deployment_full_training" or
            artifact.get("feature_order") != FEATURE_ORDER or
            artifact.get("report_oof_scores_apply_to_this_model") is not False):
        raise ValueError("Deployment artifact metadata differs")
    return artifact


def score(records, vectors, artifact):
    import numpy as np

    X = np.asarray(vectors, dtype=np.float64)
    margins = artifact["pipeline"].decision_function(X)
    risks = 1 / (1 + np.exp(-np.clip(margins, -60, 60)))
    output = []
    by_label = {label: Counter() for label in ("clean", "mf_tt")}
    for record, margin, risk in zip(records, margins, risks):
        risk = float(risk)
        level = "low" if risk < .30 else "medium" if risk < .80 else "high"
        action = {"low": "pass", "medium": "repair", "high": "block"}[level]
        by_label[record["record_label"]][level] += 1
        output.append({"image_id": str(record["image_id"]),
                       "record_label": record["record_label"],
                       "features": record["features_all"]["features"],
                       "decision_margin": float(margin), "risk_score": risk,
                       "risk_level": level, "action": action,
                       "detector_scenario": artifact["scenario"],
                       "detector_purpose": artifact["purpose"]})
    return output, {label: {level: by_label[label][level] for level in ("low", "medium", "high")}
                    for label in by_label}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(CAPTION_NAMES), required=True)
    parser.add_argument("--scenario", choices=("natural", "stress"), required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--deployment-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--inspect-only", action="store_true",
                        help="Validate feature pairing without loading the model or writing")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    records, vectors = read_features(args.features, args.model, args.count)
    print("Validated:", len(records), "feature records", flush=True)
    if args.inspect_only:
        print("CROSS_MODEL_FEATURES_VALIDATED")
        return
    if args.output.exists():
        raise ValueError("Refusing to overwrite existing output: %s" % args.output)
    artifact = verified_deployment(args.deployment_model, args.model, args.scenario)
    output, summary = score(records, vectors, artifact)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        raise ValueError("Temporary output already exists: %s" % temporary)
    payload = {"schema_version": "1.0", "purpose": "deployment_inference",
               "report_oof_metrics_apply": False, "second_stage_repair_performed": False,
               "caption_model": args.model, "scenario": args.scenario,
               "model_path": str(args.deployment_model), "feature_source": str(args.features),
               "feature_order": FEATURE_ORDER, "num_image_ids": args.count,
               "num_records": len(output), "risk_counts": summary, "records": output}
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print("CROSS_MODEL_DEPLOYMENT_SCORES_OK", args.output, flush=True)


if __name__ == "__main__":
    main()
