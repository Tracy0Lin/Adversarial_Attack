"""Score saved captions on CPU without rerunning the attack or defense models."""

import argparse
import contextlib
import json
import sys
import uuid
from pathlib import Path

from target_similarity import score_captions


def read_job(root, job_id, kind):
    uuid.UUID(job_id)
    path = root / job_id
    status = json.loads((path / "status.json").read_text(encoding="utf-8"))
    if status.get("kind") != kind or status.get("state") != "done":
        raise ValueError(f"{job_id} is not a completed {kind} job")
    return path, status["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--attack-job-id", required=True)
    parser.add_argument("--defense-job-id", required=True)
    args = parser.parse_args()
    root = args.results_root.resolve(strict=True)
    _, attack = read_job(root, args.attack_job_id, "attack")
    defense_dir, defense = read_job(root, args.defense_job_id, "defend_pair")

    import torch
    import clip
    with contextlib.redirect_stdout(sys.stderr):
        model, _ = clip.load("ViT-B/32", device="cpu", jit=False)
    model.eval()
    result = score_captions(model, clip, torch, "cpu", attack["target_caption"],
                            defense["clean"]["base_caption"],
                            defense["attacked"]["base_caption"],
                            defense["attacked"]["final_caption"])
    path = defense_dir / "target_similarity.json"
    temporary = defense_dir / "target_similarity.tmp"
    temporary.write_text(json.dumps({"attack_job_id": args.attack_job_id,
                                     "target_similarity": result}, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
