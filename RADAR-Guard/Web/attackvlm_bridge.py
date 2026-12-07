"""Flask adapter for the frozen BLIP handoff. No research code is changed here.

Register with: app.register_blueprint(attackvlm_bp)
The existing Flask process and the attackvlm Python environment stay separate.
"""

import json
import hashlib
import os
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from flask import Blueprint, abort, jsonify, request, send_from_directory, url_for


attackvlm_bp = Blueprint("attackvlm_bridge", __name__, url_prefix="/api/attackvlm")
_queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="attackvlm_gpu")
_write_lock = threading.Lock()
_allowed_suffixes = {".png", ".jpg", ".jpeg", ".webp"}


def _setting(key, required=True):
    value = os.environ.get(key)
    if required and not value:
        raise RuntimeError(f"Missing server setting: {key}")
    return Path(value).expanduser().resolve() if value else None


def _jobs_root():
    root = _setting("ATTACKVLM_RESULTS")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _paths():
    bundle = _setting("ATTACKVLM_BUNDLE")
    python = _setting("ATTACKVLM_PYTHON")
    if not (bundle / "tools/run_attack_cli.py").is_file():
        raise RuntimeError("Missing BLIP handoff scripts")
    if not python.is_file():
        raise RuntimeError("Missing attackvlm Python")
    return bundle, python


@lru_cache(maxsize=1)
def _formal_cases(pairing_path):
    """Read the existing SD 1.4 pairing; check it against the frozen manifest."""
    pairing = json.loads(Path(pairing_path).read_text(encoding="utf-8"))
    manifest_path = Path(pairing["manifest"]).resolve(strict=True)
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != pairing["manifest_sha256"]:
        raise ValueError("Formal manifest hash does not match the SD pairing")
    manifest = json.loads(manifest_bytes)
    paired = pairing["samples"]
    reference = {row["sample_id"]: row for row in manifest["samples"]}
    if len(paired) != 1000 or len(reference) != 1000 or pairing["num_samples"] != 1000:
        raise ValueError("Formal pairing or manifest must contain 1000 samples")
    cases = {}
    for row in paired:
        sample_id = row["sample_id"]
        ref = reference.get(sample_id)
        if (sample_id in cases or ref is None or
                row["source_image"] != ref["source_experiment_path"] or
                row["target_caption"] != ref["target_caption"]):
            raise ValueError(f"Formal case {sample_id} does not match the manifest")
        cases[sample_id] = (row, ref)
    return cases, Path(pairing["paired_target_directory"]).resolve(), manifest_path.parent.parent / "data/source_images/class0"


def _formal_case(sample_id):
    if len(sample_id) != 4 or not sample_id.isascii() or not sample_id.isdecimal():
        raise ValueError("Use a four-digit formal case ID (0001–1000)")
    pairing_path = _setting("ATTACKVLM_PAIRING_JSON")
    cases, target_root, source_root = _formal_cases(str(pairing_path))
    if sample_id not in cases:
        raise ValueError("Formal case ID is not in the SD pairing")
    case, ref = cases[sample_id]
    source_link = Path(case["source_image"])
    target_link = Path(case["paired_target_image"])
    if (source_link.parent.resolve() != source_root.resolve() or
            target_link.parent.resolve() != target_root or
            source_link.suffix.lower() not in _allowed_suffixes or
            target_link.suffix.lower() != ".png"):
        raise ValueError("Formal case images are outside their expected directories")
    source = source_link.resolve(strict=True)
    target = target_link.resolve(strict=True)
    if (source_link.is_symlink() and
            source != Path(ref["source_original_path"]).resolve(strict=True)):
        raise ValueError("Formal source link does not match the original COCO image")
    if (target_link.is_symlink() and
            target != Path(case["raw_target_image"]).resolve(strict=True)):
        raise ValueError("Formal target link does not match the generated SD image")
    if hashlib.sha256(target.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError("SD target image hash does not match the pairing")
    return source, target, case["target_caption"]


def _job_dir(job_id):
    try:
        uuid.UUID(job_id)
    except (ValueError, TypeError):
        abort(404)
    path = _jobs_root() / job_id
    if not path.is_dir():
        abort(404)
    return path


def _save_status(job_dir, state, **fields):
    status = {"job_id": job_dir.name, "state": state, **fields}
    with _write_lock:
        temporary = job_dir / "status.tmp"
        temporary.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
        temporary.replace(job_dir / "status.json")


def _new_job(kind):
    path = _jobs_root() / str(uuid.uuid4())
    path.mkdir()
    _save_status(path, "queued", kind=kind)
    return path


def _upload_image(field, folder):
    uploaded = request.files.get(field)
    if uploaded is None or not uploaded.filename:
        raise ValueError(f"Upload {field}")
    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in _allowed_suffixes:
        raise ValueError(f"Unsupported image type for {field}")
    folder.mkdir(exist_ok=True)
    dest = folder / (field + suffix)
    uploaded.save(dest)
    try:
        header = dest.read_bytes()[:12]
        valid = ((suffix == ".png" and header.startswith(b"\x89PNG\r\n\x1a\n")) or
                 (suffix in (".jpg", ".jpeg") and header.startswith(b"\xff\xd8\xff")) or
                 (suffix == ".webp" and header[:4] == b"RIFF" and header[8:12] == b"WEBP"))
        if not valid:
            raise ValueError("Image header does not match its extension")
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise ValueError(f"Invalid image for {field}") from exc
    return dest


def _file_url(job_dir, path):
    path = Path(path).resolve()
    try:
        relative = path.relative_to(job_dir.resolve())
    except ValueError as exc:
        raise RuntimeError("The CLI returned a file outside this job") from exc
    if not path.is_file():
        raise RuntimeError(f"CLI output missing: {relative}")
    return url_for("attackvlm_bridge.job_file", job_id=job_dir.name,
                   filename=relative.as_posix())


def _invoke(command, job_dir):
    completed = subprocess.run(command, text=True, capture_output=True,
                               timeout=3600, check=False)
    (job_dir / "runner.log").write_text(
        completed.stderr + "\n" + completed.stdout, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"Experiment process exited with code {completed.returncode}; check runner.log")
    try:
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError("Experiment process did not return JSON; check runner.log") from exc


def _work(job_dir, kind, input_data):
    # URL generation in a worker needs the request's host; use a path-only result
    # and make the public URLs in the status endpoint below.
    _save_status(job_dir, "running", kind=kind)
    try:
        bundle, python = _paths()
        if kind == "attack":
            source, target, caption, sample_id = input_data
            raw = _invoke([str(python), str(bundle / "tools/run_attack_cli.py"),
                           "--source-image", str(source), "--target-image", str(target),
                           "--target-caption", caption, "--output", str(job_dir / "output")],
                          job_dir)
            result = {"sample_id": sample_id, "target_caption": caption,
                      "mfii_image": str(Path(raw["mfii_image"]).resolve().relative_to(job_dir)),
                      "mftt_image": str(Path(raw["mftt_image"]).resolve().relative_to(job_dir)),
                      "caption_file": str(Path(raw["caption_file"]).resolve().relative_to(job_dir))}
            for name in ("mfii_image", "mftt_image", "caption_file"):
                if not (job_dir / result[name]).is_file():
                    raise RuntimeError(f"Missing {name}")
            result["attack_caption"] = (job_dir / result["caption_file"]).read_text(
                encoding="utf-8").strip().splitlines()[-1]
            # 對原始來源圖執行 BLIP 推論，將原圖語意一併回傳給網頁
            clean_input_dir = job_dir / "clean_input" / "class0"
            clean_input_dir.mkdir(parents=True, exist_ok=True)

            clean_image = clean_input_dir / f"0001{source.suffix.lower()}"
            shutil.copyfile(source, clean_image)

            clean_caption_file = job_dir / "clean_caption.txt"
            clean_caption_script = (
                bundle / "original" / "project" / "work_code" / "generate_captions.py"
            )

            caption_run = subprocess.run(
                [
                    str(python),
                    str(clean_caption_script),
                    "--img_path", str(clean_input_dir.parent),
                    "--output_path", str(clean_caption_file),
                    "--model_name", "blip_caption",
                    "--model_type", "base_coco",
                    "--batch_size", "1",
                    "--num_samples", "1",
                    "--num_workers", "0",
                ],
                cwd=str(bundle),
                text=True,
                capture_output=True,
                timeout=3600,
                check=False,
            )

            (job_dir / "clean_caption.log").write_text(
                caption_run.stderr + "\n" + caption_run.stdout,
                encoding="utf-8",
            )

            if caption_run.returncode != 0:
                raise RuntimeError(
                    "原圖 BLIP 推論失敗，請查看 clean_caption.log"
                )

            clean_caption_lines = clean_caption_file.read_text(
                encoding="utf-8"
            ).strip().splitlines()

            if not clean_caption_lines:
                raise RuntimeError("BLIP 沒有產生原圖描述")

            result["clean_caption"] = clean_caption_lines[-1]
        elif kind == "defend_pair":
            source, attacked, model, target_caption, attack_job_id = input_data
            raw = _invoke([str(python), str(Path(__file__).with_name("defend_pair_cli.py")),
                           "--bundle", str(bundle), "--source", str(source),
                           "--attacked", str(attacked), "--model", str(model),
                           "--target-caption", target_caption,
                           "--repaired-output", str(job_dir / "repaired")], job_dir)
            result = {"attack_job_id": attack_job_id, "clean": raw["clean"],
                      "attacked": raw["attacked"],
                      "target_similarity": raw["target_similarity"]}
            for side in (result["clean"], result["attacked"]):
                if side.get("repaired_image_path"):
                    path = Path(side.pop("repaired_image_path")).resolve()
                    side["repaired_image"] = str(path.relative_to(job_dir))
                    if not path.is_file():
                        raise RuntimeError("Missing repaired image")
        else:
            image, scenario, image_id, model = input_data
            command = [str(python), str(bundle / "tools/defend_cli.py"),
                       "--image", str(image), "--repaired-output", str(job_dir / "repaired")]
            if model is None:
                command += ["--scenario", scenario, "--image-id", image_id]
            else:
                command += ["--model", str(model)]
            result = _invoke(command, job_dir)
            if result.get("repaired_image_path"):
                path = Path(result.pop("repaired_image_path")).resolve()
                result["repaired_image"] = str(path.relative_to(job_dir))
                if not path.is_file():
                    raise RuntimeError("Missing repaired image")
        _save_status(job_dir, "done", kind=kind, result=result)
    except Exception as exc:
        _save_status(job_dir, "failed", kind=kind, error=str(exc))


@attackvlm_bp.route("/cases/<sample_id>", methods=["GET"])
def case_info(sample_id):
    try:
        source, target, caption = _formal_case(sample_id)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        return jsonify(error=str(exc)), 404
    return jsonify(sample_id=sample_id, target_caption=caption,
                   source_image_url=url_for("attackvlm_bridge.case_image", sample_id=sample_id, kind="source"),
                   target_image_url=url_for("attackvlm_bridge.case_image", sample_id=sample_id, kind="target"))


@attackvlm_bp.route("/cases/<sample_id>/images/<kind>", methods=["GET"])
def case_image(sample_id, kind):
    if kind not in ("source", "target"):
        abort(404)
    try:
        source, target, _ = _formal_case(sample_id)
    except (ValueError, KeyError, OSError, RuntimeError):
        abort(404)
    image = source if kind == "source" else target
    return send_from_directory(image.parent, image.name)


@attackvlm_bp.route("/attack", methods=["POST"])
def attack():
    """Attack one verified COCO1000 source/SD-target/caption triple by ID."""
    try:
        _paths()
        body = request.get_json(silent=True) or {}
        sample_id = body.get("sample_id")
        if not isinstance(sample_id, str):
            raise ValueError("Provide a four-digit formal case ID")
        original_source, original_target, caption = _formal_case(sample_id)
        job = _new_job("attack")
        source = job / ("source_image" + original_source.suffix.lower())
        target = job / "target_image.png"
        try:
            shutil.copyfile(original_source, source)
            shutil.copyfile(original_target, target)
        except OSError:
            shutil.rmtree(job)
            raise
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        return jsonify(error=str(exc)), 400
    _queue.submit(_work, job, "attack", (source, target, caption, sample_id))
    return jsonify(job_id=job.name, status_url=url_for("attackvlm_bridge.job_status", job_id=job.name)), 202


@attackvlm_bp.route("/defend-job", methods=["POST"])
def defend_job():
    """Score the clean and generated MF-tt images with a separately labelled model."""
    try:
        _paths()
        model = _setting("ATTACKVLM_DEPLOYMENT_MODEL")
        if not model.is_file():
            raise ValueError("Deployment model unavailable")
        body = request.get_json(silent=True) or {}
        attack_job = _job_dir(body.get("attack_job_id"))
        state = json.loads((attack_job / "status.json").read_text(encoding="utf-8"))
        if state.get("kind") != "attack" or state.get("state") != "done":
            raise ValueError("Attack job has not completed")
        source = next((attack_job / name for name in ("source_image.png", "source_image.jpg",
                      "source_image.jpeg", "source_image.webp") if (attack_job / name).is_file()), None)
        attacked = attack_job / state["result"]["mftt_image"]
        if source is None or not attacked.is_file():
            raise ValueError("Attack images unavailable")
        target_caption = state["result"].get("target_caption")
        if not isinstance(target_caption, str) or not target_caption.strip():
            raise ValueError("Attack job is missing its target caption")
        job = _new_job("defend_pair")
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        return jsonify(error=str(exc)), 400
    _queue.submit(_work, job, "defend_pair", (source, attacked, model,
                                              target_caption, attack_job.name))
    return jsonify(job_id=job.name, status_url=url_for("attackvlm_bridge.job_status", job_id=job.name)), 202


@attackvlm_bp.route("/defend-demo", methods=["POST"])
def defend_demo():
    """Replay a trusted formal case; never accept image_id supplied with a random upload."""
    try:
        _paths()
        cases = _setting("ATTACKVLM_CASES_JSON")
        manifest = json.loads(cases.read_text(encoding="utf-8"))
        key = (request.get_json(silent=True) or {}).get("case_key")
        case = manifest[key]
        scenario, image_id = case["scenario"], case["image_id"]
        if scenario not in ("natural", "stress") or not image_id:
            raise ValueError("Invalid case metadata")
        original = Path(case["image_path"]).resolve(strict=True)
        if original.suffix.lower() not in _allowed_suffixes:
            raise ValueError("Invalid case image")
        job = _new_job("defend_demo")
        image = job / ("case" + original.suffix.lower())
        shutil.copyfile(original, image)
    except (KeyError, TypeError, OSError, ValueError, RuntimeError) as exc:
        return jsonify(error=f"Demo case unavailable: {exc}"), 400
    _queue.submit(_work, job, "defend_demo", (image, scenario, image_id, None))
    return jsonify(job_id=job.name, status_url=url_for("attackvlm_bridge.job_status", job_id=job.name)), 202


@attackvlm_bp.route("/defend-upload", methods=["POST"])
def defend_upload():
    """Use only an independently validated deployment model for new uploads."""
    try:
        _paths()
        model = _setting("ATTACKVLM_DEPLOYMENT_MODEL")
        if not model.is_file():
            raise ValueError("Deployment model unavailable")
        job = _new_job("defend_upload")
        image = _upload_image("image", job)
    except (ValueError, RuntimeError) as exc:
        return jsonify(error=str(exc)), 400
    _queue.submit(_work, job, "defend_upload", (image, None, None, model))
    return jsonify(job_id=job.name, status_url=url_for("attackvlm_bridge.job_status", job_id=job.name)), 202


@attackvlm_bp.route("/jobs/<job_id>", methods=["GET"])
def job_status(job_id):
    job = _job_dir(job_id)
    status = json.loads((job / "status.json").read_text(encoding="utf-8"))
    if status["state"] == "done":
        result = status["result"]
        if status["kind"] == "defend_pair" and "target_similarity" not in result:
            sidecar = job / "target_similarity.json"
            if sidecar.is_file():
                saved = json.loads(sidecar.read_text(encoding="utf-8"))
                result["target_similarity"] = saved["target_similarity"]
                result["attack_job_id"] = saved["attack_job_id"]
        for key in ("mfii_image", "mftt_image", "repaired_image"):
            if key in result:
                result[key + "_url"] = _file_url(job, job / result[key])
        if status["kind"] == "defend_pair":
            for side in ("clean", "attacked"):
                if result[side].get("repaired_image"):
                    result[side]["repaired_image_url"] = _file_url(job, job / result[side]["repaired_image"])
    return jsonify(status)


@attackvlm_bp.route("/jobs/<job_id>/files/<path:filename>", methods=["GET"])
def job_file(job_id, filename):
    job = _job_dir(job_id)
    path = (job / filename).resolve()
    try:
        path.relative_to(job.resolve())
    except ValueError:
        abort(404)
    if path.suffix.lower() not in _allowed_suffixes:
        abort(404)
    return send_from_directory(job, filename)
