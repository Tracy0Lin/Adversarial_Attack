#!/usr/bin/env python3
"""Check AttackVLM report numbers against committed experiment results (CPU only).

Run from any directory: python RADAR-Guard/AttackVLM/scripts/verify_reported_numbers.py
This checks saved results and their internal counts; it does not rerun VLM inference.
"""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(relative):
    return json.loads((RESULTS / relative).read_text(encoding="utf-8"))


def check(name, actual, expected):
    if actual != expected:
        raise AssertionError(f"{name}: got {actual!r}; expected {expected!r}")
    print(f"OK {name}: {actual}")


def auc_from_scores(rows):
    """Mann-Whitney AUROC with average ranks for identical margins."""
    pairs = sorted((score, label) for label, _, score, _, _ in rows)
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC needs both classes")
    positive_ranks = 0.0
    start = 0
    while start < len(pairs):
        end = start + 1
        while end < len(pairs) and pairs[end][0] == pairs[start][0]:
            end += 1
        positive_ranks += sum(label for _, label in pairs[start:end]) * (start + 1 + end) / 2
        start = end
    return (positive_ranks - positives * (positives + 1) / 2) / (positives * negatives)


def check_oof(name, path, metrics, label_field, prediction_field):
    with (ROOT / path).open(newline="", encoding="utf-8") as stream:
        rows = [
            (int(r[label_field]), int(r[prediction_field]), float(r["decision_margin"]),
             r["image_id"], r["fold"])
            for r in csv.DictReader(stream)
        ]
    check(f"{name} OOF records", len(rows), 2000)
    by_id = {}
    for label, _, _, image_id, fold in rows:
        by_id.setdefault(image_id, set()).add((label, fold))
    check(f"{name} paired group folds", len(by_id), 1000)
    if any(len(values) != 2 or len({fold for _, fold in values}) != 1
           for values in by_id.values()):
        raise AssertionError(f"{name}: clean/attack pair split across folds")
    for key, actual in (
        ("tn", sum(y == 0 and p == 0 for y, p, _, _, _ in rows)),
        ("fp", sum(y == 0 and p == 1 for y, p, _, _, _ in rows)),
        ("fn", sum(y == 1 and p == 0 for y, p, _, _, _ in rows)),
        ("tp", sum(y == 1 and p == 1 for y, p, _, _, _ in rows)),
    ):
        check(f"{name} recomputed {key}", actual, metrics[key])
    actual_auc = auc_from_scores(rows)
    if abs(actual_auc - metrics["roc_auc"]) > 1e-8:
        raise AssertionError(f"{name}: AUROC {actual_auc} differs from {metrics['roc_auc']}")
    print(f"OK {name} recomputed AUROC: {actual_auc:.7f}")


def main():
    blip_natural = read(
        "blip/formal_tests/paper_coco1000_v1/tcvad/experiment2_sss_blip/"
        "formal/final_pipeline/results/radar_vlm_final_pipeline_summary.json"
    )["summary"]
    blip_stress = read(
        "blip/formal_tests/attackvlm_three_scenarios_v1/blip/"
        "experiment2_stress/tcvad/final_pipeline/formal/final_pipeline/"
        "results/radar_vlm_final_pipeline_summary.json"
    )["summary"]
    for scenario, summary, before, after in (
        ("natural", blip_natural, 572, 22),
        ("stress", blip_stress, 1000, 28),
    ):
        security = summary["cascade_security"]
        check(f"blip {scenario} before", security["deterministic_success_before"], before)
        check(f"blip {scenario} after", security["final_successful_attacks"], after)
        check(f"blip {scenario} ASR", security["final_effective_asr"], after / 1000)
        check(
            f"blip {scenario} remaining routes",
            security["low_successful_attacks_passed"]
            + security["medium_successful_after_sss"],
            after,
        )
    check("blip stress stage1 FN", blip_stress["stage1_only"]["FN"], 33)
    check("blip stress stage2-alone FN", blip_stress["stage2_alone_operational"]["FN"], 32)
    check("blip stress full FP", blip_stress["stage1_plus_stage2"]["FP"], 5)

    for scenario, prefix, filename in (
        ("natural", "paper_coco1000_v1/tcvad/experiment1_blip", "blip_rbf_svm_group5fold_oof_predictions.csv"),
        ("stress", "attackvlm_three_scenarios_v1/blip/experiment2_stress/tcvad/stage1", "blip_rbf_svm_group5fold_oof_predictions.csv"),
    ):
        base = f"runtime/blip/reference_data/project/formal_tests/{prefix}/results/"
        metrics = json.loads((ROOT / (base + "blip_rbf_svm_group5fold_oof_metrics.json")).read_text())["overall_oof_metrics"]
        check_oof(f"blip {scenario}", base + filename, metrics, "true_label", "predicted_label")

    for model, expected in (
        ("vitgpt2", ((938, 62, 49, 951, 0.978021), (940, 60, 42, 958, 0.982082))),
        ("git", ((809, 191, 350, 650, 0.7753145), (829, 171, 151, 849, 0.906096))),
    ):
        for scenario, values in zip(("natural", "stress"), expected):
            path = (
                f"{model}/natural/defense/svm_group5fold/results.json"
                if scenario == "natural"
                else f"{model}/stress/tcvad/stage1/svm_group5fold/results.json"
            )
            oof = read(path)["oof"]
            for key, want in zip(("tn", "fp", "fn", "tp", "roc_auc"), values):
                check(f"{model} {scenario} OOF {key}", round(oof[key], 7), round(want, 7))
            check(f"{model} {scenario} OOF total", sum(oof[k] for k in ("tn", "fp", "fn", "tp")), 2000)
            check_oof(f"{model} {scenario}", "results/" + path.replace("results.json", "oof_predictions.csv"),
                      oof, "y_true", "prediction")

    for model, before, after in (("vitgpt2", 516, 38), ("git", 146, 11)):
        pipeline = read(f"{model}/natural/sss_bilateral_strong/results.json")["full_pipeline"]
        check(f"{model} natural before", pipeline["raw_target_success_before"], before)
        check(f"{model} natural after", pipeline["raw_target_success_after"], after)
        check(f"{model} natural ASR", pipeline["raw_asr_after"], after / 1000)

    vit_stress = read("vitgpt2/stress/tcvad/stage2_medium/results.json")
    v = vit_stress["summary"]
    check("vitgpt2 stress attack remaining", v["low_attacks_passed"] + v["medium_attacks_remaining"], 64)
    check("vitgpt2 stress ASR", v["final_asr"], 0.064)
    preserved = sum(
        record["original_to_filtered_caption_similarity"] >= 0.8
        for record in vit_stress["medium_records"] if record["label"] == "clean"
    )
    check("vitgpt2 stress clean medium retained", preserved, 79)
    check("vitgpt2 stress clean FP under caption-retention rule", v["clean_high_blocked"] + v["clean_medium_processed"] - preserved, 61)

    git_stress = read("git/stress/tcvad/final_pipeline/results/git_experiment2_final_pipeline_summary.json")
    g = git_stress["summary"]
    check("git stress remaining", g["attack_outcome"]["final_successful_attacks"], 69)
    check("git stress ASR", g["attack_outcome"]["final_asr"], 0.069)
    check("git stress clean FP under caption-retention rule", g["full_pipeline"]["FP"], 91)
    for model, path, after in (
        ("vitgpt2", "vitgpt2/attack_only/tcvad/full_pipeline/results/vitgpt2_experiment3_summary.json", 64),
        ("git", "git/attack_only/results/git_experiment3_attack_only_summary.json", 69),
    ):
        check(f"{model} attack only after", read(path)["summary"]["final_successful_attacks"], after)

    print("ATTACKVLM_SAVED_RESULTS_VERIFIED")


if __name__ == "__main__":
    main()
