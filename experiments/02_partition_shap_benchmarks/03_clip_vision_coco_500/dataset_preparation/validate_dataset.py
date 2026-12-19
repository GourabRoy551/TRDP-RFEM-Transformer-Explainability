"""Phase 2 validation: independently re-check the 500-image COCO val2017 selection.

Re-reads every file from disk and recomputes hashes, sizes, the seed-42 permutation and
the first-500-valid selection; nothing written by prepare_dataset.py is trusted. Writes
dataset_validation_report.md and exits non-zero if any check fails.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "dataset_source" / "val2017"
ARCHIVE = ROOT / "dataset_source" / "val2017.zip"
SHAP_PROJECT = ROOT / "clip_vision_shap_500"
IMAGES_DIR = SHAP_PROJECT / "data" / "images"
IMAGES_CSV = SHAP_PROJECT / "data" / "images.csv"
CANDIDATES_CSV = ROOT / "dataset_selection_candidates.csv"
MANIFEST_CSV = ROOT / "dataset_manifest.csv"
SOURCE_INFO = ROOT / "dataset_source_info.json"
REPORT = ROOT / "dataset_validation_report.md"
SEED, TARGET = 42, 500
LOADER_COLUMNS = ["image_id", "image_path", "width", "height", "sha256"]
MANIFEST_REQUIRED = [
    "image_id", "source_dataset", "source_split", "source_filename", "coco_image_id", "selection_rank",
    "width", "height", "original_mode", "rgb_mode", "file_size_bytes", "sha256", "selected_status", "validation_status",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def decode(path: Path) -> tuple[int, int, str] | None:
    try:
        with Image.open(path) as handle:
            handle.load()
            rgb = handle.convert("RGB")
            rgb.load()
            return (*handle.size, rgb.mode) if handle.size[0] > 0 and handle.size[1] > 0 else None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append((name, bool(passed), detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name}{' - ' + detail if detail else ''}")

    info = json.loads(SOURCE_INFO.read_text(encoding="utf-8"))
    archive_sha = sha256(ARCHIVE)
    check("archive SHA-256 equals recorded value", archive_sha == info["archive"]["sha256"], archive_sha)

    manifest_fields, manifest = read_csv(MANIFEST_CSV)
    loader_fields, loader = read_csv(IMAGES_CSV)
    _, candidates = read_csv(CANDIDATES_CSV)
    selected = sorted((r for r in manifest if r["selected"] == "1"), key=lambda r: int(r["selection_rank"]))

    # ---- source enumeration and the deterministic selection, recomputed from disk
    names = sorted(p.name for p in SPLIT_DIR.iterdir() if p.is_file() and re.match(r"^\d{12}\.jpg$", p.name))
    all_entries = sorted(p.name for p in SPLIT_DIR.iterdir())
    check("source split contains only COCO image files", names == all_entries, f"{len(all_entries)} entries")
    check("manifest covers every source file once", sorted(r["source_filename"] for r in manifest) == names, f"{len(manifest)} rows")
    order = [names[i] for i in np.random.default_rng(SEED).permutation(len(names))]
    check("manifest candidate order = default_rng(42) permutation of sorted filenames",
          [r["source_filename"] for r in sorted(manifest, key=lambda r: int(r["candidate_rank"]))] == order)
    check("candidates CSV order = same permutation", [r["source_filename"] for r in candidates] == order, f"{len(candidates)} rows")
    status = {r["source_filename"]: r["validation_status"] for r in manifest}
    recomputed_validity = {}
    expected: list[str] = []
    for name in order:  # walk the fixed order, re-validating until the quota is filled
        if len(expected) == TARGET:
            break
        recomputed_validity[name] = decode(SPLIT_DIR / name) is not None and (SPLIT_DIR / name).stat().st_size > 0
        if recomputed_validity[name]:
            expected.append(name)
    check("re-validated candidates up to the 500th agree with manifest status",
          all((status[n] == "valid") == v for n, v in recomputed_validity.items()), f"{len(recomputed_validity)} re-checked")
    check("selection = first 500 valid in candidate order", [r["source_filename"] for r in selected] == expected)
    check("candidates CSV selected flags agree with manifest",
          {r["source_filename"] for r in candidates if r["selected"] == "1"} == set(expected))

    # ---- counts and uniqueness
    files_on_disk = sorted(p.name for p in IMAGES_DIR.iterdir())
    check("exactly 500 files in images directory", len(files_on_disk) == TARGET and all((IMAGES_DIR / n).is_file() for n in files_on_disk),
          f"{len(files_on_disk)} entries")
    check("exactly 500 manifest rows selected", len(selected) == TARGET, f"{len(selected)}")
    check("selection ranks are 1..500", [int(r["selection_rank"]) for r in selected] == list(range(1, TARGET + 1)))
    check("images.csv has exactly 500 rows", len(loader) == TARGET, f"{len(loader)}")
    check("images.csv columns", loader_fields[:5] == LOADER_COLUMNS, ",".join(loader_fields))
    check("manifest has all required columns", all(c in manifest_fields for c in MANIFEST_REQUIRED))
    for column in ("image_id", "image_path", "sha256"):
        values = [r[column] for r in loader]
        check(f"all {column} values unique (images.csv)", len(set(values)) == len(values) and all(values))
    check("image IDs follow COCO_<12-digit filename stem>",
          all(r["image_id"] == "COCO_" + Path(r["image_path"]).stem for r in loader))
    check("images.csv rows = manifest selected rows (same order and values)",
          [[r[c] for c in LOADER_COLUMNS] for r in loader] == [[r[c] for c in LOADER_COLUMNS] for r in selected])
    check("manifest constants", all(r["source_dataset"] == "COCO" and r["source_split"] == "val2017" for r in manifest))
    check("coco_image_id = integer filename stem", all(int(Path(r["source_filename"]).stem) == int(r["coco_image_id"]) for r in manifest))

    # ---- every selected file: present, readable, size / dimensions / hash
    missing, extra = sorted(set(expected) - set(files_on_disk)), sorted(set(files_on_disk) - set(expected))
    check("no selected file missing from images directory", not missing, f"{len(missing)} missing")
    check("no unselected file in images directory", not extra, f"{len(extra)} extra")
    unreadable, size_bad, dim_bad, hash_bad, source_bad, path_bad, mode_bad = [], [], [], [], [], [], []
    for row in selected:
        resolved = (IMAGES_CSV.parent.parent / row["image_path"]).resolve()  # same rule as the SHAP loader
        path = IMAGES_DIR / row["source_filename"]
        if resolved != path.resolve() or not resolved.exists():
            path_bad.append(row["image_id"])
        decoded = decode(path)
        if decoded is None:
            unreadable.append(row["image_id"])
            continue
        if (decoded[0], decoded[1]) != (int(row["width"]), int(row["height"])):
            dim_bad.append(row["image_id"])
        if decoded[2] != "RGB" or row["rgb_mode"] != "RGB":
            mode_bad.append(row["image_id"])
        if path.stat().st_size != int(row["file_size_bytes"]):
            size_bad.append(row["image_id"])
        digest = sha256(path)
        if digest != row["sha256"]:
            hash_bad.append(row["image_id"])
        if digest != sha256(SPLIT_DIR / row["source_filename"]):
            source_bad.append(row["image_id"])
    check("every image_path resolves (loader rule: images.csv/../..) to the copied file", not path_bad, f"{len(path_bad)} bad")
    check("every selected file readable by Pillow and convertible to RGB", not unreadable and not mode_bad,
          f"{len(unreadable)} unreadable, {len(mode_bad)} not RGB")
    check("every width and height matches the manifest", not dim_bad, f"{len(dim_bad)} mismatched")
    check("every file size matches the manifest", not size_bad, f"{len(size_bad)} mismatched")
    check("every SHA-256 matches the manifest", not hash_bad, f"{len(hash_bad)} mismatched")
    check("every copy is byte-identical to its untouched source file", not source_bad, f"{len(source_bad)} mismatched")
    check("all SHA-256 values unique across the selection", len({r["sha256"] for r in selected}) == TARGET)

    passed = all(ok for _, ok, _ in checks)
    modes = {}
    for row in selected:
        modes[row["original_mode"]] = modes.get(row["original_mode"], 0) + 1
    widths, heights = [int(r["width"]) for r in selected], [int(r["height"]) for r in selected]
    sel = info["selection"]
    lines = [
        "# Dataset validation report (Phase 2)",
        "",
        f"- Validated: {datetime.now(timezone.utc).isoformat(timespec='seconds')} (UTC)",
        f"- Validator: `dataset_tools/validate_dataset.py`, interpreter `{sys.executable}`",
        f"- Overall result: **{'PASS' if passed else 'FAIL'}** ({sum(ok for _, ok, _ in checks)}/{len(checks)} checks)",
        "",
        "## Source",
        "",
        f"- Dataset / split: COCO / val2017 (official archive `{info['archive']['url']}`)",
        f"- Archive: `dataset_source/val2017.zip`, {info['archive']['size_bytes']:,} bytes",
        f"- Archive SHA-256: `{info['archive']['sha256']}`",
        f"- Archive MD5: `{info['archive']['md5']}`",
        f"- Extracted split: `dataset_source/val2017/`, {len(names)} files (all CRC-checked on extraction)",
        "",
        "## Selection rule",
        "",
        "Sort all val2017 filenames; permute with `numpy.random.default_rng(42).permutation`; walk that order and",
        "accept the first 500 valid images (exists, non-empty, Pillow decodes, converts to RGB, positive size).",
        "Content was not inspected and no SHAP output exists yet.",
        "",
        f"- Candidates: {sel['candidates']} | valid: {sel['valid_candidates']} | invalid: {sel['invalid_candidates']}",
        f"- The 500th image was accepted at candidate rank {sel['candidate_rank_of_500th_selection']}; "
        f"invalid candidates skipped before that: {sel['invalid_before_quota_filled']}",
        f"- Selected original modes: {', '.join(f'{k} {v}' for k, v in sorted(modes.items()))} (all convert to RGB)",
        f"- Selected sizes: width {min(widths)}–{max(widths)}, height {min(heights)}–{max(heights)} px",
        "",
        "## Checks",
        "",
        "| # | Check | Result | Detail |",
        "|---:|---|:---:|---|",
        *[f"| {i} | {name} | {'PASS' if ok else 'FAIL'} | {detail} |" for i, (name, ok, detail) in enumerate(checks, 1)],
        "",
        "## Files",
        "",
        f"- `dataset_selection_candidates.csv`: {len(candidates)} rows (every candidate in permuted order)",
        f"- `dataset_manifest.csv`: {len(manifest)} rows, {len(selected)} selected",
        f"- `clip_vision_shap_500/data/images.csv`: {len(loader)} rows; SHA-256 `{sha256(IMAGES_CSV)}`",
        f"- `dataset_manifest.csv` SHA-256 `{sha256(MANIFEST_CSV)}`",
        f"- `dataset_selection_candidates.csv` SHA-256 `{sha256(CANDIDATES_CSV)}`",
        f"- `clip_vision_shap_500/data/images/`: {len(files_on_disk)} files",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{'PASS' if passed else 'FAIL'}: {sum(ok for _, ok, _ in checks)}/{len(checks)} checks; report {REPORT}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
