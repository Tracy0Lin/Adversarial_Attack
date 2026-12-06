#!/usr/bin/env python3
"""Portable GIT/ViT-GPT2 21-caption entry point; original scripts are archived.

The historical transform and decoding settings are retained. This new entry
point has not yet been checked against a fresh GPU run of the original scripts.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


ROTATIONS = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
SCALES = [0.90, 0.92, 0.94, 0.96, 0.98, 1.02, 1.04, 1.06, 1.08, 1.10]
TRANSFORMS = (["rotate_m" + str(abs(n)) if n < 0 else "rotate_p" + str(n)
               for n in ROTATIONS] +
              ["rescale_%03d" % round(s * 100) for s in SCALES])
ORDER = ["base"] + TRANSFORMS
MODELS = {
    "git": ("microsoft/git-large-coco", "b644b0b41274649f87de8846fa15f9a22dad7583",
            "git_large_coco", "GIT-large-COCO"),
    "vitgpt2": ("nlpconnect/vit-gpt2-image-captioning",
                "dc68f91c06a1ba6f15268e5b9c13ae7a7c514084",
                "vitgpt2", "ViT-GPT2"),
}


def image_index(folder):
    if not folder.is_dir():
        raise ValueError("Missing image directory: %s" % folder)
    result = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in result:
                raise ValueError("Duplicate image ID: %s" % path.stem)
            result[path.stem] = path
    return result


def atomic_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def existing_pair(path, image_id, source_paths, model_name):
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["image_id"] != image_id or payload["caption_model"]["name"] != model_name:
            return None
        for label, source in source_paths.items():
            record = payload["records"][label]
            if (record["source_path"] != str(source) or
                    record["source_sha256"] != sha256(source) or
                    record["caption_order"] != ORDER):
                return None
            if list(record["transform_captions"]) != TRANSFORMS:
                return None
            if record["num_captions"] != 21 or record["empty_caption_count"] != 0:
                return None
            if not all(str(c).strip() for c in [record["base_caption"]] +
                       list(record["transform_captions"].values())):
                return None
        return payload
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return None


def variants(path, tf):
    from PIL import Image

    with Image.open(path) as opened:
        metadata = {"source_size": list(opened.size), "source_mode": opened.mode,
                    "source_format": opened.format}
        base = opened.convert("RGB").resize((224, 224))
    images = [("base", base)]
    for degree, name in zip(ROTATIONS, TRANSFORMS[:10]):
        images.append((name, tf.rotate(base, degree)))
    for scale, name in zip(SCALES, TRANSFORMS[10:]):
        intermediate = base.resize((max(10, int(224 * scale)),
                                    max(10, int(224 * scale))))
        images.append((name, intermediate.resize((224, 224))))
    if [name for name, _ in images] != ORDER:
        raise RuntimeError("Transform order changed")
    return metadata, images


def load_model(name, device, local_only):
    import numpy as np
    import torch
    from transformers import AutoProcessor, AutoTokenizer, GitForCausalLM
    from transformers import ViTImageProcessor, VisionEncoderDecoderModel

    checkpoint, revision, _, _ = MODELS[name]
    kwargs = {"revision": revision, "local_files_only": local_only}
    if name == "git":
        model = GitForCausalLM.from_pretrained(checkpoint, **kwargs)
        processor = AutoProcessor.from_pretrained(checkpoint, **kwargs)
        tokenizer = processor.tokenizer
        image_processor = processor.image_processor
    else:
        model = VisionEncoderDecoderModel.from_pretrained(checkpoint, **kwargs)
        image_processor = ViTImageProcessor.from_pretrained(checkpoint, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    mean = torch.tensor(image_processor.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(image_processor.image_std, device=device).view(1, 3, 1, 1)

    def caption(image):
        array = np.array(image.convert("RGB"), copy=True)
        if array.shape != (224, 224, 3):
            raise ValueError("Expected a 224x224 RGB image")
        pixels = torch.from_numpy(array).permute(2, 0, 1).float().unsqueeze(0).to(device)
        pixels = (pixels / 255.0 - mean) / std
        generation = {}
        if name == "git":
            bos = model.generation_config.bos_token_id
            if bos is None:
                bos = model.config.bos_token_id
            if bos is None:
                raise RuntimeError("GIT beginning-of-sequence token missing")
            generation["input_ids"] = torch.full((1, 1), int(bos),
                                                  dtype=torch.long, device=device)
        with torch.inference_mode():
            tokens = model.generate(pixel_values=pixels, do_sample=False,
                                    num_beams=4, max_new_tokens=32, **generation)
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    return caption


def make_record(image_id, label, path, tf, caption):
    metadata, images = variants(path, tf)
    texts = {}
    for key, image in images:
        result = ""
        for _ in range(3):
            result = caption(image)
            if result:
                break
        if not result:
            raise RuntimeError("Empty caption: %s %s %s" % (image_id, label, key))
        texts[key] = result
    return {"image_id": image_id, "label": label, "source_path": str(path),
            "source_sha256": sha256(path),
            **metadata, "standardized_size": [224, 224],
            "base_caption": texts["base"],
            "transform_captions": {key: texts[key] for key in TRANSFORMS},
            "caption_order": ORDER, "num_base_captions": 1,
            "num_transform_captions": 20, "num_captions": 21,
            "empty_caption_count": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--attack-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Use the pinned Hugging Face revision from the local cache")
    parser.add_argument("--inspect-only", action="store_true",
                        help="Validate input pairing without importing models or writing output")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    clean, attack = image_index(args.clean_dir), image_index(args.attack_dir)
    if len(clean) != args.count or len(attack) != args.count or set(clean) != set(attack):
        raise ValueError("Expected %d matching clean/attack image IDs; got %d/%d" %
                         (args.count, len(clean), len(attack)))
    ids = sorted(clean)
    print("Validated paired IDs:", len(ids), "first:", ids[0], "last:", ids[-1], flush=True)
    if args.inspect_only:
        print("CROSS_MODEL_INPUTS_OK")
        return

    import torch
    import torchvision.transforms.functional as tf

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no output was changed")
    torch.manual_seed(20260729)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(20260729)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    _, _, model_name, display = MODELS[args.model]
    per_id = args.output_root / "captions/per_id"
    complete, pending = {}, []
    for image_id in ids:
        paths = {"clean": clean[image_id], "mf_tt": attack[image_id]}
        saved = existing_pair(per_id / (model_name + "_21captions_" + image_id + ".json"),
                              image_id, paths, model_name)
        if saved is None:
            pending.append(image_id)
        else:
            complete[image_id] = saved
    print("Model:", display, "resumed:", len(complete), "pending:", len(pending), flush=True)
    if pending:
        caption = load_model(args.model, args.device, args.local_files_only)
        for image_id in pending:
            paths = {"clean": clean[image_id], "mf_tt": attack[image_id]}
            records = {label: make_record(image_id, label, path, tf, caption)
                       for label, path in paths.items()}
            payload = {"schema_version": "1.0", "experiment": "TC-VAD %s full caption generation" % display,
                       "caption_model": {"name": model_name, "model_type": MODELS[args.model][0]},
                       "image_id": image_id, "output_size": [224, 224],
                       "rotation_degrees": ROTATIONS, "rescale_factors": SCALES,
                       "records": records}
            atomic_json(payload, per_id / (model_name + "_21captions_" + image_id + ".json"))
            complete[image_id] = payload
            print("%s: 42 captions" % image_id, flush=True)
    all_records = [complete[image_id]["records"][label]
                   for image_id in ids for label in ("clean", "mf_tt")]
    summary = {"num_image_ids": args.count, "num_records": args.count * 2,
               "num_captions_per_record": 21, "num_transform_captions_per_record": 20,
               "total_captions": args.count * 42, "empty_caption_count": 0}
    combined = {"schema_version": "1.0", "experiment": "TC-VAD %s all captions" % display,
                "caption_model": {"name": model_name, "model_type": MODELS[args.model][0]},
                "output_size": [224, 224], "rotation_degrees": ROTATIONS,
                "rescale_factors": SCALES, "caption_order": ORDER,
                "paired_image_ids": ids, "summary": summary, "records": all_records}
    output = args.output_root / ("captions/%s_21captions_%dpairs.json" %
                                 (model_name, args.count))
    atomic_json(combined, output)
    print("CROSS_MODEL_CAPTIONS_OK", output)


if __name__ == "__main__":
    main()
