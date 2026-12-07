#!/usr/bin/env python3
"""Compare one fresh GPU caption pair per model to archived stress captions.

Run on the original AttackVLM GPU host with its cached GIT and ViT-GPT2 weights.
Only reads the original experiment and release files; writes under --work-root.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


CASES = (
    ("git", "git_dataset.zip", "stress/clean/class0/", "stress/attack/class0/",
     "attackvlm_three_scenarios_v1/git_large_coco/experiment2_stress/"
     "tcvad/stage1/captions/git_large_coco_21captions_1000pairs.json",
     "git_large_coco"),
    ("vitgpt2", "vitgpt2_dataset.zip", "stress/clean/", "stress/attack/",
     "attackvlm_three_scenarios_v1/vitgpt2/experiment2_stress/"
     "tcvad/stage1/captions/vitgpt2_21captions_experiment2_1000pairs.json",
     "vitgpt2"),
)
TRANSFORMS = (["rotate_m" + str(i) for i in range(5, 0, -1)]
              + ["rotate_p" + str(i) for i in range(1, 6)]
              + ["rescale_%03d" % i for i in (90, 92, 94, 96, 98, 102, 104, 106, 108, 110)])


def digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def archive_member(archive, prefix, image_id):
    matches = [info.filename for info in archive.infolist()
               if not info.is_dir() and info.filename.startswith(prefix)
               and Path(info.filename).stem == image_id
               and Path(info.filename).suffix.lower() in (".png", ".jpg", ".jpeg")]
    if len(matches) != 1:
        raise ValueError("Expected exactly one %s%s image, found %d" %
                         (prefix, image_id, len(matches)))
    return matches[0]


def by_label(records, image_id):
    matched = {item["label"]: item for item in records if str(item["image_id"]) == image_id}
    if set(matched) != {"clean", "mf_tt"}:
        raise ValueError("Reference pair is incomplete: " + image_id)
    return matched


def captions(row):
    if list(row["transform_captions"]) != TRANSFORMS:
        raise ValueError("Caption transform order differs")
    return [row["base_caption"]] + [row["transform_captions"][name] for name in TRANSFORMS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(
        "/workspace/projects/couser/RADAR_Guard_GitHub_Staging_20261125/upload_ready/AttackVLM"))
    parser.add_argument("--original-root", type=Path, default=Path(
        "/workspace/projects/couser/AttackVLM_Official_Reproduction"))
    parser.add_argument("--work-root", type=Path, default=Path(
        "/home/couser/AttackVLM_gpu_smoke/stress_image_smoke_20261207"))
    parser.add_argument("--generator", type=Path, default=Path(
        "/home/couser/AttackVLM_gpu_smoke/generate_cross_model_captions.py"))
    parser.add_argument("--inspect-only", action="store_true",
                        help="Check image/archived-source SHA-256 without GPU or writing files")
    args = parser.parse_args()
    prepared = []
    for model, zip_name, clean_prefix, attack_prefix, relative_caption, output_name in CASES:
        ref_path = args.original_root / "formal_tests" / relative_caption
        zip_path = args.release_root / "data" / zip_name
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
        ids = reference["paired_image_ids"]
        if len(ids) != 1000:
            raise ValueError("Expected 1000 saved image IDs in " + str(ref_path))
        image_id = str(ids[0])
        saved = by_label(reference["records"], image_id)
        members = {}
        with zipfile.ZipFile(zip_path) as archive:
            for label, prefix in (("clean", clean_prefix), ("mf_tt", attack_prefix)):
                member = archive_member(archive, prefix, image_id)
                old_path = Path(saved[label]["source_path"])
                if not old_path.is_file():
                    raise FileNotFoundError("Archived caption image missing: " + str(old_path))
                with archive.open(member) as stream, old_path.open("rb") as original:
                    from_zip, from_old = digest(stream), digest(original)
                if from_zip != from_old:
                    raise ValueError("ZIP and archived image bytes differ: %s %s" % (model, label))
                members[label] = {"member": member, "source_sha256": from_zip}
        prepared.append((model, zip_path, ref_path, image_id, saved, output_name, members))
        print("Preflight OK:", model, "stress", image_id,
              "both ZIP images equal original caption sources", flush=True)
    if args.inspect_only:
        print("ATTACKVLM_STRESS_IMAGE_INPUTS_VERIFIED")
        return

    report = {"scope": "One fresh stress image pair per model; no full-image or repair audit",
              "cases": {}}
    for model, zip_path, ref_path, image_id, saved, output_name, members in prepared:
        input_root = args.work_root / "inputs" / model
        paths = {}
        with zipfile.ZipFile(zip_path) as archive:
            for label in ("clean", "mf_tt"):
                member = members[label]["member"]
                folder = input_root / label
                folder.mkdir(parents=True, exist_ok=True)
                destination = folder / (image_id + Path(member).suffix)
                with archive.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
                with destination.open("rb") as stream:
                    if digest(stream) != members[label]["source_sha256"]:
                        raise ValueError("Extracted image differs: " + str(destination))
                paths[label] = folder
        output = args.work_root / "output" / model
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        subprocess.run([sys.executable, "-u", str(args.generator), "--model", model,
                        "--clean-dir", str(paths["clean"]), "--attack-dir", str(paths["mf_tt"]),
                        "--output-root", str(output), "--count", "1", "--device", "cuda",
                        "--local-files-only"], check=True, env=env)
        new_path = output / "captions" / (output_name + "_21captions_1pairs.json")
        fresh = json.loads(new_path.read_text(encoding="utf-8"))
        generated = by_label(fresh["records"], image_id)
        mismatches = []
        for label in ("clean", "mf_tt"):
            old_texts, new_texts = captions(saved[label]), captions(generated[label])
            for index, (old, new) in enumerate(zip(old_texts, new_texts)):
                if old != new:
                    mismatches.append({"label": label, "caption_name":
                                       "base" if index == 0 else TRANSFORMS[index - 1],
                                       "saved": old, "fresh": new})
        report["cases"][model] = {"scenario": "stress", "image_id": image_id,
                                  "reference_caption_file": str(ref_path),
                                  "reference_caption_sha256": digest_file(ref_path),
                                  "generated_caption_file": str(new_path),
                                  "generated_caption_sha256": digest_file(new_path),
                                  "source_images": members, "captions_compared": 42,
                                  "mismatch_count": len(mismatches),
                                  "first_mismatches": mismatches[:5]}
        print(model, "stress captions compared: 42; mismatches:", len(mismatches), flush=True)
    report["both_stress_pairs_exact"] = all(
        case["mismatch_count"] == 0 for case in report["cases"].values())
    args.work_root.mkdir(parents=True, exist_ok=True)
    report_path = args.work_root / "stress_image_caption_smoke_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Audit JSON:", report_path, flush=True)
    print("ATTACKVLM_STRESS_IMAGE_CAPTIONS_EXACT" if report["both_stress_pairs_exact"]
          else "ATTACKVLM_STRESS_IMAGE_CAPTIONS_DIFFER", flush=True)
    if not report["both_stress_pairs_exact"]:
        raise SystemExit(1)


def digest_file(path):
    with path.open("rb") as stream:
        return digest(stream)


if __name__ == "__main__":
    main()
