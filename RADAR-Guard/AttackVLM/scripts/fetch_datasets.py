#!/usr/bin/env python3
"""Fetch four AttackVLM data ZIPs from a Release, falling back to Git LFS.

The expected SHA-256 values come from the committed data/SHA256SUMS.txt.
Only downloaded files that pass verification are installed into data/.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = "Tracy0Lin/Adversarial_Attack"
ASSETS = {
    "shared_inputs.zip": "attackvlm_shared_inputs.zip",
    "blip_dataset.zip": "attackvlm_blip_dataset.zip",
    "vitgpt2_dataset.zip": "attackvlm_vitgpt2_dataset.zip",
    "git_dataset.zip": "attackvlm_git_dataset.zip",
}


def expected_hashes():
    rows = (DATA / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    values = {}
    for row in rows:
        digest, name = row.split(maxsplit=1)
        values[name.strip()] = digest.lower()
    if set(values) != set(ASSETS):
        raise ValueError("SHA256SUMS.txt does not list exactly the four expected ZIPs")
    return values


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid(path, expected):
    return path.is_file() and sha256(path) == expected


def release_download(tag, asset, dest):
    if shutil.which("gh") is None:
        return "GitHub CLI (gh) is not installed"
    result = subprocess.run(
        ["gh", "release", "download", tag, "--repo", REPO,
         "--pattern", asset, "--dir", str(dest)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode != 0:
        return result.stderr.strip() or f"gh exited with {result.returncode}"
    return None


def lfs_download(name):
    if shutil.which("git") is None:
        return "Git is not installed"
    result = subprocess.run(
        ["git", "lfs", "pull", "--include", f"RADAR-Guard/AttackVLM/data/{name}", "--exclude", ""],
        cwd=ROOT.parents[1], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        return result.stderr.strip() or f"git lfs exited with {result.returncode}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="list filenames and Release asset names")
    mode.add_argument("--verify", action="store_true", help="verify existing files; download nothing")
    mode.add_argument("--all", action="store_true", help="download all four datasets")
    mode.add_argument("--only", choices=ASSETS, metavar="ZIP", help="download one dataset")
    parser.add_argument("--tag", default="vlattack-data-v1", help="Release tag (default: %(default)s)")
    args = parser.parse_args()
    expected = expected_hashes()
    if args.list:
        for name, asset in ASSETS.items():
            print(f"{name} <- {asset}; sha256={expected[name]}")
        return 0
    names = [args.only] if args.only else list(ASSETS)
    failed = []
    for name in names:
        target = DATA / name
        if valid(target, expected[name]):
            print(f"OK {name} (existing, SHA-256 verified)")
            continue
        if args.verify:
            print(f"MISSING OR INVALID {name}")
            failed.append(name)
            continue
        print(f"Fetching {name} from Release {args.tag}...", flush=True)
        with tempfile.TemporaryDirectory(prefix="attackvlm_data_") as temp:
            tmpdir = Path(temp)
            release_error = release_download(args.tag, ASSETS[name], tmpdir)
            candidate = tmpdir / ASSETS[name]
            if release_error is None and valid(candidate, expected[name]):
                partial = target.with_suffix(target.suffix + ".part")
                try:
                    shutil.copyfile(candidate, partial)
                    if not valid(partial, expected[name]):
                        raise ValueError(f"SHA-256 mismatch after copying {name}")
                    partial.replace(target)
                finally:
                    partial.unlink(missing_ok=True)
                print(f"OK {name} (Release, SHA-256 verified)")
                continue
            if release_error is None:
                release_error = "asset missing or SHA-256 mismatch"
        print(f"Release unavailable for {name}: {release_error}; trying Git LFS...", flush=True)
        lfs_error = lfs_download(name)
        if lfs_error is None and valid(target, expected[name]):
            print(f"OK {name} (Git LFS, SHA-256 verified)")
            continue
        failed.append(name)
        print(f"FAILED {name}: {lfs_error or 'Git LFS file missing or SHA-256 mismatch'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
