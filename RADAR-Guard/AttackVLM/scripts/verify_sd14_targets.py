#!/usr/bin/env python3
"""Verify archived SD1.4 target prompts, seeds, log and pairing on CPU."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path


FORMAL = Path("results/blip/formal_tests/paper_coco1000_v1/target_generation")
SOURCES = Path("scripts_original")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def archived_bytes(path, entry):
    raw = path.read_bytes()
    if "stored_gzip_sha256" in entry:
        require(digest(raw) == entry["stored_gzip_sha256"], f"Compressed log changed: {path}")
        raw = gzip.decompress(raw)
    if len(raw) == entry["size_bytes"] and digest(raw) == entry["sha256"]:
        return raw
    canonical = raw.replace(b"\r\n", b"\n")
    require("canonical_lf_sha256" in entry and
            len(canonical) == entry["canonical_lf_size_bytes"] and
            digest(canonical) == entry["canonical_lf_sha256"],
            f"Content changed beyond line endings: {path}")
    return canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--paired-dir", type=Path,
                        help="Optional extracted shared_inputs target_images.../class0 folder")
    args = parser.parse_args()
    root = args.release_root
    folder = root / FORMAL
    provenance = json.loads((folder / "source_provenance.json").read_text(encoding="utf-8"))
    data = {item["path"]: archived_bytes(folder / item["path"], item)
            for item in provenance["files"]}
    source_provenance = json.loads(
        (root / SOURCES / "sd14_recovered_sources_sha256.json").read_text(encoding="utf-8"))
    require(len(source_provenance["source_files"]) == 5, "Missing original SD1.4 scripts")
    for item in source_provenance["source_files"]:
        original = (root / SOURCES / item["path"]).read_bytes()
        # Git on Windows may convert line endings during patch application.
        require(digest(original) == item["sha256"] or
                digest(original.replace(b"\r\n", b"\n")) == item["sha256"],
                f"Original SD1.4 script differs: {item['path']}")

    manifest_raw = data["manifests/coco1000_attack_manifest.json"]
    manifest = json.loads(manifest_raw)
    pairing = json.loads(data["formal1000/sd14_target_1000_pairing.json"])
    prompts = data["captions/target_captions_1000.txt"].decode("utf-8").splitlines()
    log = data["logs/sd14_target_1000_fixed_pythonpath_20260812_003104.log.gz"].decode(
        "utf-8", errors="replace")

    # The manifest SHA is over the source bytes, before Windows newline conversion.
    require(pairing["manifest_sha256"] == next(
        item["sha256"] for item in provenance["files"]
        if item["path"] == "manifests/coco1000_attack_manifest.json"),
        "Pairing refers to a different source manifest")
    require(len(prompts) == len(manifest["samples"]) == len(pairing["samples"]) == 1000,
            "Expected 1,000 prompts, manifest rows and pairing rows")
    require(all(prompt.strip() for prompt in prompts), "Blank target prompt")
    require((pairing["seed_start"], pairing["seed_end"]) == (2024, 3023),
            "Seed range differs")
    require(pairing["settings"] == {
        "model": "Stable Diffusion v1.4", "sampler": "PLMS", "steps": 50,
        "guidance_scale": 7.5, "height": 512, "width": 512,
    }, "Generation settings differ")
    generated = [(int(i), int(seed)) for i, seed in re.findall(
        r"TARGET_GENERATION_SAMPLE index=(\d+) seed=(\d+)", log)]
    require(generated == [(i, 2023 + i) for i in range(1, 1001)],
            "Log does not show 1,000 ordered samples with matching seeds")
    require("SD14_TARGET_1000_VALIDATION_OK" in log and
            "正式 Raw 圖片數： 1000" in log, "Final image validation absent from log")
    runner = (root / SOURCES /
              "formal_tests/paper_coco1000_v1/scripts/run_sd14_target_1000_resume.sh").read_text(encoding="utf-8")
    for option in ("--ddim_steps 50", "--plms", "--ddim_eta 0.0", "--n_samples 1",
                   "--H 512", "--W 512", "--scale 7.5", "--seed \"$START_SEED\""):
        require(option in runner, f"Formal runner missing {option}")

    hashes_checked = 0
    for index, (prompt, sample, pair) in enumerate(
        zip(prompts, manifest["samples"], pairing["samples"]), 1):
        sample_id = f"{index:04d}"
        seed = 2023 + index
        require(sample["sample_id"] == pair["sample_id"] == sample_id and
                sample["target_caption"] == pair["target_caption"] == prompt and
                sample["target_image_generation"]["sample_seed"] == pair["seed"] == seed and
                sample["target_image_generation"]["base_seed"] == 2024,
                f"Prompt, ID or seed mismatch: {sample_id}")
        require(Path(pair["raw_target_image"]).name == f"{index - 1:05d}.png" and
                Path(pair["paired_target_image"]).name == f"{sample_id}.png" and
                pair["size"] == [512, 512] and pair["mode"] == "RGB" and
                bool(re.fullmatch(r"[0-9a-f]{64}", pair["sha256"])),
                f"Image metadata mismatch: {sample_id}")
        if args.paired_dir is not None:
            image = args.paired_dir / f"{sample_id}.png"
            require(digest(image.read_bytes()) == pair["sha256"],
                    f"Paired image SHA-256 mismatch: {image}")
            hashes_checked += 1

    if args.paired_dir is not None:
        require(len(list(args.paired_dir.glob("*.png"))) == 1000,
                "Paired image directory must contain exactly 1,000 PNG files")
    print("SD14_TARGET_SAVED_RECORDS_VERIFIED")
    print("prompt/manifest/pairing/log: 1000 aligned records")
    print("PLMS, 50 steps, guidance 7.5, 512x512; seeds 2024..3023")
    print("paired image SHA-256 checked:", hashes_checked)


if __name__ == "__main__":
    main()
