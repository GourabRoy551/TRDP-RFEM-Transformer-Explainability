"""Validate annotations/pointing_game_boxes.csv against the 500 frozen images.

Default (draft) mode checks structure and geometry; ``--final`` additionally requires
every row to be approved (no draft / rejected rows) and freezes the CSV's SHA-256 in
annotations/pointing_game_boxes.sha256. Both modes also require that no SHAP output
exists yet, so approval provably happens before SHAP is run. Exit code 0 = all passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_common import (  # noqa: E402
    ANNOTATIONS_DIR,
    BOX_COLUMNS,
    BOXES_CSV,
    FROZEN_IMAGES_CSV_SHA256,
    IMAGES_CSV,
    METRICS_ROOT,
    SHAP_PROJECT,
    clip_crop_box,
    intersection,
    load_images,
    read_csv,
)

STATUSES = {"draft", "approved", "rejected"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate pointing-game boxes.")
    parser.add_argument("--final", action="store_true", help="require all rows approved and freeze the CSV hash")
    parser.add_argument("--csv", type=Path, default=BOXES_CSV)
    args = parser.parse_args()

    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, problems: list[str] | None = None, detail: str = "") -> None:
        problems = problems or []
        text = detail or (f"{len(problems)} problem(s)" + (": " + "; ".join(problems[:8]) if problems else ""))
        results.append((name, bool(ok), text))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} - {text}")

    images = load_images()
    sizes = {row["image_id"]: (int(row["width"]), int(row["height"])) for row in images}
    columns, rows = read_csv(args.csv)

    check("frozen Phase 2 image list unchanged", sha256(IMAGES_CSV) == FROZEN_IMAGES_CSV_SHA256 and len(images) == 500,
          detail=f"{len(images)} images, images.csv sha256 {sha256(IMAGES_CSV)[:16]}...")
    shap_outputs = [p for folder in (SHAP_PROJECT / "outputs", METRICS_ROOT / "outputs") for p in folder.rglob("*") if p.is_file()]
    check("no SHAP / metric output exists yet (anti-leakage)", not shap_outputs, [str(p) for p in shap_outputs])
    check("columns are exactly the required ones", columns == BOX_COLUMNS, detail=",".join(columns))

    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    missing = [i for i in sizes if i not in by_image]
    unknown = sorted(set(by_image) - set(sizes))
    check("every image has at least one box (no image missing)", not missing, missing)
    check("no unknown image ID", not unknown, unknown)

    bad_numbers, bad_order, out_of_bounds, no_target, bad_ids, multi_target, no_crop, bad_status = ([] for _ in range(8))
    for row in rows:
        tag = f"{row['image_id']}#{row['box_id']}"
        try:
            x0, y0, x1, y1 = (float(row[k]) for k in ("x0", "y0", "x1", "y1"))
        except (TypeError, ValueError):
            bad_numbers.append(tag)
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            bad_numbers.append(tag)
            continue
        if not (x0 < x1 and y0 < y1):
            bad_order.append(tag)
        if row["image_id"] in sizes:
            width, height = sizes[row["image_id"]]
            if not (0 <= x0 and 0 <= y0 and x1 <= width and y1 <= height):
                out_of_bounds.append(f"{tag} ({x0},{y0},{x1},{y1}) in {width}x{height}")
        if not row["target_object"].strip():
            no_target.append(tag)
        if row["status"] not in STATUSES:
            bad_status.append(f"{tag}={row['status']!r}")
    for image_id, items in by_image.items():
        ids = [item["box_id"] for item in items]
        if not all(i.isdigit() and int(i) > 0 for i in ids) or len(set(ids)) != len(ids):
            bad_ids.append(f"{image_id} {ids}")
        if len({item["target_object"].strip() for item in items}) != 1:
            multi_target.append(image_id)
        if image_id in sizes:
            crop = clip_crop_box(*sizes[image_id])
            boxes = []
            for item in items:
                try:
                    boxes.append(tuple(float(item[k]) for k in ("x0", "y0", "x1", "y1")))
                except ValueError:
                    pass
            if not any(intersection(box, crop) for box in boxes):
                no_crop.append(image_id)
    check("coordinates are finite numbers", not bad_numbers, bad_numbers)
    check("x0 < x1 and y0 < y1", not bad_order, bad_order)
    check("boxes lie inside image bounds", not out_of_bounds, out_of_bounds)
    check("every box has a target description", not no_target, no_target)
    check("box_id positive and unique within each image", not bad_ids, bad_ids)
    check("one target per image (multiple boxes = instances of the same target)", not multi_target, multi_target)
    check("every target has a box intersecting the CLIP centre crop", not no_crop, no_crop)
    check("status is draft / approved / rejected", not bad_status, bad_status)

    counts = defaultdict(int)
    for row in rows:
        counts[row["status"]] += 1
    if args.final:
        not_approved = [f"{r['image_id']}#{r['box_id']}={r['status']}" for r in rows if r["status"] != "approved"]
        check("FINAL: every row approved (no draft / rejected rows)", not not_approved, not_approved)

    passed = all(ok for _, ok, _ in results)
    digest = sha256(args.csv)
    summary = {
        "validated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "final" if args.final else "draft",
        "csv": str(args.csv),
        "csv_sha256": digest,
        "rows": len(rows),
        "images_with_boxes": len(by_image),
        "status_counts": dict(counts),
        "passed": passed,
        "checks": [{"check": n, "passed": ok, "detail": d} for n, ok, d in results],
        "python": sys.executable,
    }
    (ANNOTATIONS_DIR / f"validation_{summary['mode']}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.final and passed:
        (ANNOTATIONS_DIR / "pointing_game_boxes.sha256").write_text(f"{digest}  pointing_game_boxes.csv\n", encoding="utf-8")
    print(f"{'PASS' if passed else 'FAIL'} ({summary['mode']}): {sum(ok for _, ok, _ in results)}/{len(results)} checks; "
          f"{len(rows)} rows, {len(by_image)} images, statuses {dict(counts)}; sha256 {digest}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
