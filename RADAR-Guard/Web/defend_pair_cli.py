"""Run the unchanged BLIP single-image service twice with one loaded model."""
import argparse
import contextlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--attacked", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--target-caption", required=True)
    parser.add_argument("--repaired-output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle.resolve()))
    from integration.service import BlipDefenseService
    from target_similarity import score_captions

    with contextlib.redirect_stdout(sys.stderr):
        service = BlipDefenseService(args.model.resolve())
        clean = service.defend(args.source.resolve(), args.repaired_output.resolve())
        attacked = service.defend(args.attacked.resolve(), args.repaired_output.resolve())
        similarity = score_captions(service.clip_model, service.clip, service.torch,
                                    service.device, args.target_caption,
                                    clean["base_caption"], attacked["base_caption"],
                                    attacked["final_caption"])
    print(json.dumps({"clean": clean, "attacked": attacked,
                      "target_similarity": similarity}, ensure_ascii=False))


if __name__ == "__main__":
    main()
