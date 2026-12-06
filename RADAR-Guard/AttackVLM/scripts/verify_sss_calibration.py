#!/usr/bin/env python3
"""Recompute the saved BLIP Medium-350 SSS fold selection on CPU.

This checks saved intermediate outputs. It does not rerun BLIP, CLIP or IQP
from images and must not be described as an independent image-level rerun.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


CAL_REL = Path(
    "results/blip/formal_tests/paper_coco1000_v1/tcvad/"
    "experiment2_sss_blip/formal"
)
NUMERIC_RANK_FIELDS = (
    "asr_before", "asr_after", "delta_asr_raw", "delta_asr", "iqp", "sp",
    "mss_mean", "mss_clean", "mss_mf_tt", "clip_similarity_mean",
    "target_similarity_after_mean", "sss",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(actual, expected, description):
    require(
        math.isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-11),
        f"{description}: computed {actual}, saved {expected}",
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return (int(row["fold"]), str(row["image_id"]), row["label"], row["config_name"])


def base_key(row):
    return key(row)[:3]


def mean(rows, field):
    require(bool(rows), f"Empty group for {field}")
    return statistics.fmean(float(row[field]) for row in rows)


def success(row):
    value = row["target_success_ge_0_80"]
    require(value in ("True", "False"), f"Invalid success value: {value}")
    return value == "True"


def checked_sources(cal, restore_newlines=False):
    manifest = read_json(cal / "sss_calibration_sources_sha256.json")
    require(manifest["archive_files"] == 14, "Unexpected archive file count")
    require(len(manifest["sources"]) == 14, "Incomplete source hash list")
    converted = []
    for item in manifest["sources"]:
        path = cal / item["path"]
        raw = path.read_bytes()
        if len(raw) == item["size_bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"]:
            continue
        # Git on Windows may change LF/CRLF as a patch is applied. Do not
        # mistake this for different numeric results or accept other edits.
        canonical = raw.replace(b"\r\n", b"\n")
        require(len(canonical) == item["canonical_lf_size_bytes"] and
                hashlib.sha256(canonical).hexdigest() == item["canonical_lf_sha256"],
                f"Content differs beyond line endings: {path}")
        converted.append(item["path"])
        if restore_newlines:
            if item["size_bytes"] == item["canonical_lf_size_bytes"]:
                original = canonical
            else:
                original = canonical.replace(b"\n", b"\r\n")
            require(len(original) == item["size_bytes"] and
                    hashlib.sha256(original).hexdigest() == item["sha256"],
                    f"Cannot recreate original bytes: {path}")
            path.write_bytes(original)
    if converted:
        if restore_newlines:
            print("Restored original line endings:", len(converted), "files")
        else:
            print("Equivalent content with converted line endings:", len(converted), "files")
    return converted


def check_inputs(cal, rows):
    grid = read_json(cal / "configs/sss_formal_ssa_grid.json")
    config_order = [item["name"] for item in grid["configs"]]
    require(len(config_order) == 12 and config_order[0] == "identity", "Invalid 12-config grid")
    require(len(rows) == 4200, f"Expected 4,200 complete rows, found {len(rows)}")
    by_key = {key(row): row for row in rows}
    require(len(by_key) == len(rows), "Duplicate (fold, image, label, config) in complete CSV")
    groups = {base_key(row) for row in rows}
    require(len(groups) == 350, "Expected 350 calibration inputs")
    require({r["config_name"] for r in rows} == set(config_order), "Configuration mismatch")
    for group in groups:
        require(all((*group, cfg) in by_key for cfg in config_order), f"Incomplete grid: {group}")
    require({int(r["fold"]) for r in rows} == set(range(1, 6)), "Expected five folds")
    identity = [r for r in rows if r["config_name"] == "identity"]
    require(sum(r["label"] == "mf_tt" for r in identity) == 220, "Expected 220 attacks")
    require(sum(r["label"] == "clean" for r in identity) == 130, "Expected 130 clean inputs")

    caption_records = read_json(
        cal / "calibration/captions/sss_formal_medium350_grid_21captions.json"
    )["records"]
    iqp_records = read_json(
        cal / "calibration/metrics/sss_formal_medium350_iqp_metrics.json"
    )["records"]
    image_records = read_json(
        cal / "calibration/state/sss_formal_medium350_images_manifest.json"
    )["records"]
    original_records = read_json(cal / "manifests/sss_formal_medium350_manifest.json")["records"]
    require(len(original_records) == 350, "Calibration manifest is not 350 inputs")
    require(len(caption_records) == len(iqp_records) == len(image_records) == 4200,
            "Intermediate 4,200-row record counts differ")
    for name, source in (("captions", caption_records), ("IQP", iqp_records),
                         ("images", image_records)):
        lookup = {key(r): r for r in source}
        require(len(lookup) == 4200 and lookup.keys() == by_key.keys(),
                f"{name} record keys differ from complete CSV")
        if name == "captions":
            for rec_key, value in lookup.items():
                require(len(value["captions"]) == 21, f"21 captions missing for {rec_key}")
                require(value["captions"][0].strip() == by_key[rec_key]["base_caption"],
                        f"Base caption differs for {rec_key}")
        if name == "IQP":
            for rec_key, value in lookup.items():
                near(by_key[rec_key]["iqp"], value["iqp"], f"IQP {rec_key}")
    for rec in rows:
        require(success(rec) == (float(rec["target_similarity"]) >= 0.80),
                f"Saved attack success disagrees with threshold: {key(rec)}")
        near(rec["sp"], math.sqrt(max(0.0, float(rec["clip_similarity"]) *
                                          float(rec["mss"]))), f"SP {key(rec)}")
    return by_key, config_order


def recalculate_rankings(rows, config_order, saved_rankings, saved_complete):
    calculated = []
    selection = {}
    for held_fold in range(1, 6):
        training = [r for r in rows if int(r["fold"]) != held_fold]
        identity_attacks = [r for r in training if r["config_name"] == "identity"
                            and r["label"] == "mf_tt"]
        asr_before = statistics.fmean(success(r) for r in identity_attacks)
        require(asr_before > 0.0, f"No baseline successes for fold {held_fold}")
        ranked = []
        for config in config_order:
            group = [r for r in training if r["config_name"] == config]
            attack = [r for r in group if r["label"] == "mf_tt"]
            clean = [r for r in group if r["label"] == "clean"]
            after = statistics.fmean(success(r) for r in attack)
            delta_raw = (asr_before - after) / asr_before
            delta = min(1.0, max(0.0, delta_raw))
            iqp, sp = mean(group, "iqp"), mean(group, "sp")
            rank = {
                "held_fold": held_fold, "config_name": config,
                "training_records": len(group), "training_clean": len(clean),
                "training_mf_tt": len(attack), "asr_before": asr_before,
                "asr_after": after, "delta_asr_raw": delta_raw,
                "delta_asr": delta, "iqp": iqp, "sp": sp,
                "mss_mean": mean(group, "mss"),
                "mss_clean": mean(clean, "mss"),
                "mss_mf_tt": mean(attack, "mss"),
                "clip_similarity_mean": mean(group, "clip_similarity"),
                "target_similarity_after_mean": mean(attack, "target_similarity"),
                "sss": (max(0.0, delta) * max(0.0, iqp) * max(0.0, sp)) ** (1 / 3),
            }
            ranked.append(rank)
        ranked.sort(key=lambda r: (r["sss"], r["delta_asr"], r["iqp"], r["sp"]),
                    reverse=True)
        for idx, rank in enumerate(ranked, 1):
            rank["rank"] = idx
            calculated.append(rank)
        selection[held_fold] = next(r for r in ranked if r["config_name"] != "identity")

    require(len(saved_rankings) == 60, "Expected five times 12 saved ranks")
    saved_lookup = {(int(r["held_fold"]), r["config_name"]): r for r in saved_rankings}
    require(len(saved_lookup) == 60, "Duplicate saved fold/config ranking")
    for rank in calculated:
        name = (rank["held_fold"], rank["config_name"])
        saved = saved_lookup[name]
        for field in ("rank", "training_records", "training_clean", "training_mf_tt"):
            require(rank[field] == int(saved[field]), f"{name} {field} differs")
        for field in NUMERIC_RANK_FIELDS:
            near(rank[field], saved[field], f"{name} {field}")
    for fold, rank in selection.items():
        saved = saved_complete["fold_selections"][str(fold)]
        require(rank["config_name"] == saved["config_name"], f"Fold {fold} selection differs")
        near(rank["sss"], saved["sss"], f"Fold {fold} selected SSS")
    require(len(saved_complete["fold_rankings"]) == 60, "Summary fold rankings incomplete")
    for actual, stored in zip(calculated, saved_complete["fold_rankings"]):
        require(
            actual["held_fold"] == stored["held_fold"]
            and actual["config_name"] == stored["config_name"]
            and actual["rank"] == stored["rank"],
            "Summary fold ranking sequence differs",
        )
        for field in NUMERIC_RANK_FIELDS:
            near(actual[field], stored[field], f"Summary fold {actual['held_fold']} {field}")
    return calculated, selection


def check_oof(by_key, selection, saved_oof, saved_complete):
    groups = {base_key(r) for r in by_key.values()}
    require(len(saved_oof) == len(groups) == 350, "OOF count differs")
    seen = set()
    selected = []
    for item in saved_oof:
        group = base_key(item)
        require(group not in seen and group in groups, f"Duplicate or unknown OOF input: {group}")
        seen.add(group)
        config = selection[group[0]]["config_name"]
        require(item["selected_config"] == item["config_name"] == config,
                f"Incorrect OOF routing: {group}")
        require(int(item["selection_held_fold"]) == group[0], f"Wrong OOF fold: {group}")
        original = by_key[(*group, config)]
        require(all(item[field] == value for field, value in original.items()),
                f"OOF record not copied from selected configuration: {group}")
        selected.append(item)
    attacks = [r for r in selected if r["label"] == "mf_tt"]
    clean = [r for r in selected if r["label"] == "clean"]
    baseline = [r for r in by_key.values()
                if r["config_name"] == "identity" and r["label"] == "mf_tt"]
    before = statistics.fmean(success(r) for r in baseline)
    after = statistics.fmean(success(r) for r in attacks)
    summary = saved_complete["summary"]
    for name, actual in (
        ("complete_grid_records", len(by_key)),
        ("oof_selected_records", len(selected)),
        ("oof_clean_records", len(clean)),
        ("oof_mf_tt_records", len(attacks)),
        ("oof_asr_before", before),
        ("oof_asr_after", after),
        ("oof_delta_asr", max(0.0, min(1.0, (before - after) / before))),
        ("oof_iqp_mean", mean(selected, "iqp")),
        ("oof_sp_mean", mean(selected, "sp")),
    ):
        near(actual, summary[name], f"OOF summary {name}")
    return summary


def check_twelve_config_summary(ranks, cal):
    summary = read_json(cal / "calibration/results/sss_formal_medium350_12configs_summary.json")
    saved_csv = read_csv(cal / "calibration/results/sss_formal_medium350_12configs_summary.csv")
    records = summary["records"]
    require(len(records) == len(saved_csv) == 12, "12-config summaries incomplete")
    rank_fields = ("asr_before", "asr_after", "delta_asr", "iqp", "sp",
                   "mss_mean", "clip_similarity_mean", "target_similarity_after_mean", "sss")
    sorted_records = sorted(records, key=lambda r: r["sss_mean"], reverse=True)
    require(records == sorted_records, "Final ranking not sorted by mean SSS")
    for position, (record, from_csv) in enumerate(zip(records, saved_csv), 1):
        require(record["config_name"] == from_csv["config_name"] and
                record["final_rank"] == int(from_csv["final_rank"]) == position,
                f"Summary ranking differs at position {position}")
        group = [r for r in ranks if r["config_name"] == record["config_name"]]
        require(len(group) == record["fold_count"] == 5, "Missing config fold")
        require(record["fold_ranks"] == ",".join(str(r["rank"]) for r in group),
                f"Fold rank sequence differs: {record['config_name']}")
        require(sum(r["rank"] == 1 for r in group) == record["rank1_fold_count"],
                f"Fold winner count differs: {record['config_name']}")
        near(statistics.fmean(r["rank"] for r in group), record["rank_mean"],
             f"{record['config_name']} mean rank")
        for field in rank_fields:
            values = [r[field] for r in group]
            for suffix, value in (
                ("mean", statistics.fmean(values)),
                ("std_population", statistics.pstdev(values)),
                ("min", min(values)), ("max", max(values)),
            ):
                name = f"{field}_{suffix}"
                near(value, record[name], f"{record['config_name']} {name}")
                near(record[name], from_csv[name], f"Summary CSV {record['config_name']} {name}")
        near(records[0]["sss_mean"] - record["sss_mean"], record["sss_gap_to_best"],
             f"{record['config_name']} SSS gap")
    return records[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--restore-original-newlines", action="store_true",
                        help="Restore archived LF/CRLF bytes after validating equivalent content")
    args = parser.parse_args()
    cal = args.release_root / CAL_REL
    checked_sources(cal, restore_newlines=args.restore_original_newlines)
    rows = read_csv(cal / "calibration/results/sss_formal_medium350_complete_per_record.csv")
    by_key, config_order = check_inputs(cal, rows)
    saved = read_json(cal / "calibration/results/sss_formal_medium350_complete.json")
    ranks, selection = recalculate_rankings(
        rows, config_order,
        read_csv(cal / "calibration/results/sss_formal_medium350_fold_rankings.csv"), saved,
    )
    summary = check_oof(
        by_key, selection,
        read_csv(cal / "calibration/results/sss_formal_medium350_oof_selected_records.csv"), saved,
    )
    best = check_twelve_config_summary(ranks, cal)
    print("SSS_CALIBRATION_SAVED_RESULTS_VERIFIED")
    print("grid:", len(rows), "records;", len(config_order), "configs; 5 held-out folds")
    print("selected:", {fold: value["config_name"] for fold, value in selection.items()})
    print("training-fold SSS mean:", f"{best['sss_mean']:.10f}")
    print("OOF before/after ASR:", f"{summary['oof_asr_before']:.10f}",
          f"{summary['oof_asr_after']:.10f}")
    print("OOF IQP/SP:", f"{summary['oof_iqp_mean']:.10f}",
          f"{summary['oof_sp_mean']:.10f}")


if __name__ == "__main__":
    main()
