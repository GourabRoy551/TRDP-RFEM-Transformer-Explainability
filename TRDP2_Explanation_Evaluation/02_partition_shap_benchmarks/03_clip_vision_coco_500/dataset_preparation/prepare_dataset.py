"""Phase 2: deterministic 500-image selection from the official COCO 2017 validation split.

Rule (fixed before any image is looked at, content-blind):
  1. enumerate every file of the extracted val2017 split and sort by filename;
  2. permute the sorted list with numpy.random.default_rng(42).permutation;
  3. walk the permuted order and accept the first 500 valid images.
An image is valid when it exists, is non-empty, Pillow decodes it fully, it converts to
RGB, and its width and height are positive. Every candidate is validated so that the
manifest is complete, but validity is the only thing that decides selection.

Writes (experiment root unless stated):
  dataset_selection_candidates.csv   every candidate in permuted order
  dataset_manifest.csv               every candidate with full metadata and status
  dataset_source_info.json           archive / extraction / environment record
  clip_vision_shap_500/data/images/  the 500 selected files, original COCO filenames
  clip_vision_shap_500/data/images.csv  SHAP loader list (paths relative to that project)
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "dataset_source"
ARCHIVE = SOURCE_DIR / "val2017.zip"
SPLIT_DIR = SOURCE_DIR / "val2017"
ARCHIVE_URL = "http://images.cocodataset.org/zips/val2017.zip"
SHAP_PROJECT = ROOT / "clip_vision_shap_500"
IMAGES_DIR = SHAP_PROJECT / "data" / "images"
IMAGES_CSV = SHAP_PROJECT / "data" / "images.csv"
CANDIDATES_CSV = ROOT / "dataset_selection_candidates.csv"
MANIFEST_CSV = ROOT / "dataset_manifest.csv"
SOURCE_INFO = ROOT / "dataset_source_info.json"

SEED = 42
TARGET = 500
COCO_NAME = re.compile(r"^(\d{12})\.jpg$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract_split() -> dict:
    """Extract val2017/ from the archive once; zipfile verifies every member's CRC-32."""
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if SPLIT_DIR.exists():
            print(f"reusing extracted split at {SPLIT_DIR}")
        else:
            print(f"extracting {len(members)} files from {ARCHIVE.name} ...")
            archive.extractall(SOURCE_DIR)
        mismatched = [
            info.filename for info in members
            if not (SOURCE_DIR / info.filename).is_file() or (SOURCE_DIR / info.filename).stat().st_size != info.file_size
        ]
    if mismatched:
        raise RuntimeError(f"{len(mismatched)} extracted files differ from the archive, e.g. {mismatched[:3]}")
    return {"archive_members": len(members), "extracted_files_match_archive_sizes": True}


def validate_image(path: Path) -> dict:
    """Validity test from the dataset rules; returns metadata and a status."""
    result = {"width": "", "height": "", "original_mode": "", "rgb_mode": "", "file_size_bytes": "", "error": ""}
    try:
        if not path.is_file():
            raise FileNotFoundError("file does not exist")
        size = path.stat().st_size
        result["file_size_bytes"] = size
        if size == 0:
            raise ValueError("empty file")
        with Image.open(path) as handle:
            handle.load()  # full decode
            result["original_mode"] = handle.mode
            width, height = handle.size
            rgb = handle.convert("RGB")
            rgb.load()
            result["rgb_mode"] = rgb.mode
        if rgb.mode != "RGB" or rgb.size != (width, height):
            raise ValueError(f"RGB conversion gave mode {rgb.mode} size {rgb.size}")
        if width <= 0 or height <= 0:
            raise ValueError(f"non-positive size {width}x{height}")
        result["width"], result["height"] = width, height
        result["status"] = "valid"
    except Exception as error:  # noqa: BLE001 - any failure makes the image invalid
        result["status"] = "invalid"
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def main() -> None:
    started = utc_now()
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Official archive not found: {ARCHIVE}")
    if IMAGES_DIR.exists() and any(IMAGES_DIR.iterdir()):
        raise FileExistsError(f"{IMAGES_DIR} is not empty; refusing to overwrite a previous selection.")
    for path in (CANDIDATES_CSV, MANIFEST_CSV, IMAGES_CSV, SOURCE_INFO):
        if path.exists():
            raise FileExistsError(f"{path} already exists; refusing to overwrite.")

    print(f"python: {sys.executable}")
    archive_info = {
        "url": ARCHIVE_URL,
        "path": str(ARCHIVE),
        "size_bytes": ARCHIVE.stat().st_size,
        "sha256": file_digest(ARCHIVE, "sha256"),
        "md5": file_digest(ARCHIVE, "md5"),
    }
    print(f"archive sha256 {archive_info['sha256']}  md5 {archive_info['md5']}")
    extraction = extract_split()

    entries = sorted(SPLIT_DIR.iterdir(), key=lambda p: p.name)
    candidates = [p for p in entries if p.is_file() and COCO_NAME.match(p.name)]
    others = [p.name for p in entries if p not in candidates]
    if others:
        raise RuntimeError(f"Unexpected entries in {SPLIT_DIR}: {others[:10]}")
    names = [p.name for p in candidates]
    permutation = np.random.default_rng(SEED).permutation(len(names))
    print(f"{len(names)} candidate files; permutation seed {SEED}; first five {[names[i] for i in permutation[:5]]}")

    candidate_rows, manifest_rows, selected = [], [], []
    for candidate_rank, sorted_index in enumerate(permutation.tolist(), start=1):
        name = names[sorted_index]
        path = SPLIT_DIR / name
        check = validate_image(path)
        is_selected = check["status"] == "valid" and len(selected) < TARGET
        selection_rank = len(selected) + 1 if is_selected else ""
        stem = COCO_NAME.match(name).group(1)
        image_id = f"COCO_{stem}"
        sha256 = file_digest(path) if path.is_file() else ""
        if is_selected:
            selected.append(image_id)
        candidate_rows.append({
            "candidate_rank": candidate_rank,
            "sorted_index": sorted_index,
            "source_filename": name,
            "coco_image_id": int(stem),
            "validation_status": check["status"],
            "selected": int(is_selected),
            "selection_rank": selection_rank,
        })
        manifest_rows.append({
            "image_id": image_id,
            "source_dataset": "COCO",
            "source_split": "val2017",
            "source_filename": name,
            "coco_image_id": int(stem),
            "source_path": path.relative_to(ROOT).as_posix(),
            "sorted_index": sorted_index,
            "candidate_rank": candidate_rank,
            "selection_rank": selection_rank,
            "selected": int(is_selected),
            "selected_status": "selected" if is_selected else ("not_selected_quota_full" if check["status"] == "valid" else "not_selected_invalid"),
            "validation_status": check["status"],
            "validation_error": check["error"],
            "width": check["width"],
            "height": check["height"],
            "original_mode": check["original_mode"],
            "rgb_mode": check["rgb_mode"],
            "file_size_bytes": check["file_size_bytes"],
            "sha256": sha256,
            "image_path": f"data/images/{name}" if is_selected else "",
        })
    if len(selected) != TARGET:
        raise RuntimeError(f"Only {len(selected)} valid images found; need {TARGET}.")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    loader_rows = []
    for row in sorted((r for r in manifest_rows if r["selected"]), key=lambda r: r["selection_rank"]):
        target = IMAGES_DIR / row["source_filename"]
        shutil.copy2(SPLIT_DIR / row["source_filename"], target)
        if file_digest(target) != row["sha256"]:
            raise RuntimeError(f"Copy of {row['source_filename']} does not match the source hash.")
        loader_rows.append({key: row[key] for key in ("image_id", "image_path", "width", "height", "sha256")})

    write_csv(CANDIDATES_CSV, candidate_rows)
    write_csv(MANIFEST_CSV, manifest_rows)
    write_csv(IMAGES_CSV, loader_rows)
    valid = sum(r["validation_status"] == "valid" for r in manifest_rows)
    last_needed = max(r["candidate_rank"] for r in manifest_rows if r["selected"])
    info = {
        "phase": 2,
        "started_utc": started,
        "finished_utc": utc_now(),
        "source_dataset": "COCO",
        "source_split": "val2017",
        "archive": archive_info,
        "extraction": {**extraction, "split_dir": str(SPLIT_DIR)},
        "selection": {
            "rule": "sort val2017 filenames; numpy.random.default_rng(42).permutation; accept the first 500 valid images",
            "seed": SEED,
            "target": TARGET,
            "candidates": len(names),
            "valid_candidates": valid,
            "invalid_candidates": len(names) - valid,
            "candidate_rank_of_500th_selection": last_needed,
            "invalid_before_quota_filled": sum(
                r["validation_status"] != "valid" for r in manifest_rows if r["candidate_rank"] <= last_needed
            ),
            "image_size_convention": "Pillow Image.size of the stored file (no EXIF transpose), same as the SHAP loader",
        },
        "environment": {
            "python_executable": sys.executable,
            "python": platform.python_version(),
            "numpy": metadata.version("numpy"),
            "pillow": metadata.version("pillow"),
        },
    }
    SOURCE_INFO.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"selected {len(selected)} of {len(names)} (valid {valid}); last accepted candidate rank {last_needed}")
    print(f"wrote {CANDIDATES_CSV.name}, {MANIFEST_CSV.name}, {SOURCE_INFO.name}, {IMAGES_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
