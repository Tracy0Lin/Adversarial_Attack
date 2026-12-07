#!/usr/bin/env python3
"""Audit one BLIP medium-risk repair on the original AttackVLM GPU host.

The saved final-pipeline outcome is context, not recalculated by this script.
All new outputs are kept under --work-root; formal results are read only.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


IMAGE_ID = "0028"
FOLD = "4"
CONFIG = "bilateral_strong"
ROOT = Path("/workspace/projects/couser/RADAR_Guard_GitHub_Staging_20261125/upload_ready/AttackVLM")
ORIGINAL = Path("/workspace/projects/couser/AttackVLM_Official_Reproduction")
WORK = Path("/home/couser/AttackVLM_gpu_smoke/blip_medium_repair_smoke_20261207")
CALIBRATION = ("results/blip/formal_tests/paper_coco1000_v1/tcvad/"
               "experiment2_sss_blip/formal/calibration/")
ARCHIVED = ("formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/formal/")
EXPECTED_SHA256 = {
    "calibration/state/sss_formal_medium350_images_manifest.json":
        "1e57d714a53caaab9ad4eb32acb739510fc62c019d0ace2398d076d17c940655",
    "calibration/captions/sss_formal_medium350_grid_21captions.json":
        "58d87277e2b702c245dfbdabfd657a962981517bc5558323cbea5653e750c9e0",
    "final_pipeline/results/radar_vlm_final_pipeline_summary.json":
        "ce6d7da67d83ff678bbeb2f777d0be92258e846d6b38858f396595e4ed3c26ea",
}


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def digest_file(path):
    with path.open("rb") as f:
        return digest(f)


def archived_record(release, original, relative):
    """Accept the original experiment or a copied release, with pinned bytes."""
    candidates = [original / ARCHIVED / relative]
    if relative.startswith("calibration/"):
        candidates.append(release / CALIBRATION / relative[len("calibration/"):])
    else:
        candidates.append(release / ("results/blip/" + ARCHIVED + relative))
    for path in candidates:
        if path.is_file() and digest_file(path) == EXPECTED_SHA256[relative]:
            return path
    details = ", ".join("%s (%s)" % (p, digest_file(p) if p.is_file() else "missing")
                        for p in candidates)
    raise FileNotFoundError("Matching archived record unavailable: " + details)


def select(records, **criteria):
    matches = [row for row in records if all(str(row.get(k)) == str(v)
                                            for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError("Expected one record for %r, found %d" % (criteria, len(matches)))
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=ROOT)
    parser.add_argument("--original-root", type=Path, default=ORIGINAL)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--inspect-only", action="store_true",
                        help="Verify references and input image before BLIP GPU work")
    args = parser.parse_args()
    release = args.release_root
    stage1 = release / ("results/blip/formal_tests/paper_coco1000_v1/tcvad/"
                        "experiment1_blip/results/blip_rbf_svm_group5fold_oof_predictions.csv")
    with stage1.open(encoding="utf-8", newline="") as f:
        original_score = select(csv.DictReader(f), image_id=IMAGE_ID, true_class="mf_tt")
    risk_before = float(original_score["risk_score_T1"])
    if original_score["fold"] != FOLD or not .30 <= risk_before < .80:
        raise ValueError("Archived held-out case is not fold-4 medium risk")
    manifest_path = archived_record(
        release, args.original_root,
        "calibration/state/sss_formal_medium350_images_manifest.json")
    image_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    historical_image = select(image_manifest["records"], image_id=IMAGE_ID,
                              label="mf_tt", config_name=CONFIG)
    if historical_image["parameters"] != {
            "diameter": 7, "sigma_color": 50.0, "sigma_space": 7.0}:
        raise ValueError("Original bilateral settings differ from service")
    caption_path = archived_record(
        release, args.original_root,
        "calibration/captions/sss_formal_medium350_grid_21captions.json")
    old_captions = json.loads(caption_path.read_text(encoding="utf-8"))
    historical_caption = select(old_captions["records"], image_id=IMAGE_ID,
                                label="mf_tt", config_name=CONFIG)["captions"][0]
    final_path = archived_record(
        release, args.original_root,
        "final_pipeline/results/radar_vlm_final_pipeline_summary.json")
    final_records = json.loads(final_path.read_text(encoding="utf-8"))["records"]
    saved_outcome = select(final_records, image_id=IMAGE_ID, label="mf_tt")
    if not saved_outcome["stage2_applied"] or saved_outcome["fold"] != int(FOLD):
        raise ValueError("Final-pipeline case was not treated as fold-4 medium risk")
    original_image = Path(historical_image["source_path"])
    if not original_image.is_file():
        raise FileNotFoundError("Original image unavailable: " + str(original_image))
    if original_image != (args.original_root / original_score["source_path"]):
        raise ValueError("Saved OOF and SSS source paths differ")
    zip_path = release / "data/blip_dataset.zip"
    member = "natural/mftt/class0/%s.png" % IMAGE_ID
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as stream:
            zip_digest = digest(stream)
    source_digest = digest_file(original_image)
    if zip_digest != source_digest:
        raise ValueError("ZIP MF-tt image differs from historical source image")
    runtime = release / "runtime/blip"
    folds = json.loads((runtime / "artifacts/natural/fold_test_ids.json").read_text(encoding="utf-8"))
    if sum(IMAGE_ID in ids for ids in folds.values()) != 1 or IMAGE_ID not in folds[FOLD]:
        raise ValueError("0028 does not belong to the expected held-out fold")
    if not (runtime / ("artifacts/natural/fold_%s.joblib" % FOLD)).is_file():
        raise FileNotFoundError("Held-out fold model missing")
    print("Preflight OK: BLIP natural 0028, fold 4, medium risk;"
          " ZIP and historical source SHA-256 identical", flush=True)
    if args.inspect_only:
        return

    args.work_root.mkdir(parents=True, exist_ok=True)
    input_path = args.work_root / "0028.png"
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as src, input_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if digest_file(input_path) != zip_digest:
        raise ValueError("Extracted input differs")
    repaired_dir = args.work_root / "repaired"
    log_path = args.work_root / "blip_defend.stderr.log"
    command = [sys.executable, "-u", str(runtime / "tools/defend_cli.py"),
               "--image", str(input_path), "--scenario", "natural",
               "--image-id", IMAGE_ID, "--repaired-output", str(repaired_dir)]
    with log_path.open("w", encoding="utf-8") as log:
        run = subprocess.run(command, stdout=subprocess.PIPE, stderr=log,
                             text=True, encoding="utf-8", check=False)
    if run.returncode:
        raise RuntimeError("BLIP defend failed (exit %d); read %s" % (run.returncode, log_path))
    result = json.loads(run.stdout)
    if result.get("action") != "repair":
        raise ValueError("Expected Medium -> repair, got %r" % result.get("action"))
    generated = Path(result["repaired_image_path"])
    if not generated.is_file():
        raise FileNotFoundError("Repaired image not written: " + str(generated))
    repaired_digest = digest_file(generated)
    report = {
        "scope": "One formal BLIP medium attack image; original GPU environment; no full-run rerun",
        "image_id": IMAGE_ID, "scenario": "natural", "held_out_fold": int(FOLD),
        "source_zip_member": member, "source_sha256": zip_digest,
        "saved_stage1_risk": risk_before, "fresh_stage1_risk": result["risk_score"],
        "risk_absolute_difference": abs(risk_before - result["risk_score"]),
        "fresh_action": result["action"],
        "repair_config": CONFIG,
        "saved_repaired_sha256": historical_image["sha256"],
        "fresh_repaired_sha256": repaired_digest,
        "repaired_image_exact": repaired_digest == historical_image["sha256"],
        "saved_repaired_base_caption": historical_caption,
        "fresh_repaired_base_caption": result["final_caption"],
        "repaired_base_caption_exact": result["final_caption"] == historical_caption,
        "saved_attack_success_before": saved_outcome["attack_success_before"],
        "saved_attack_success_after_sss": saved_outcome["attack_success_after_sss"],
        "new_attack_success_recalculated": False,
        "saved_repaired_image_manifest_sha256": digest_file(manifest_path),
        "saved_repaired_captions_sha256": digest_file(caption_path),
    }
    report_path = args.work_root / "blip_medium_repair_smoke_audit.json"
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, report_path)
    print("Action:", result["action"], "risk saved/fresh:", risk_before,
          result["risk_score"], flush=True)
    print("Repaired image SHA-256 exact:", report["repaired_image_exact"], flush=True)
    print("Repaired caption exact:", report["repaired_base_caption_exact"], flush=True)
    print("Audit JSON:", report_path, flush=True)
    if report["repaired_image_exact"] and report["repaired_base_caption_exact"]:
        print("ATTACKVLM_BLIP_MEDIUM_REPAIR_IMAGE_AND_CAPTION_EXACT")
    else:
        print("ATTACKVLM_BLIP_MEDIUM_REPAIR_DIFFERENCES_FOUND")


if __name__ == "__main__":
    main()
