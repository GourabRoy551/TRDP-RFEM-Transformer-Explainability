"""Deterministic CLIP Vision smoke-set selection from the frozen manifest and the author-approved target boxes.

No SHAP or RFEM value is used. Rules (ties -> earliest manifest row; an image is never chosen twice):
  first_manifest_image, second_manifest_image, most_landscape (max w/h), most_portrait (min w/h),
  most_square (min |log(w/h)|), smallest_target (min union-box area / image area),
  off_centre_target (max distance of the target-box centroid from the CLIP crop centre, in crop half-widths).
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from generate import VISION_METRICS_SRC, image_rows, load_models, load_settings  # noqa: E402
from model_wrapper import crop_box_in_original  # noqa: E402
from p01_paths import read_json, sha256_file, utc_now, write_json  # noqa: E402

BOXES = VISION_METRICS_SRC.parent / "annotations" / "pointing_game_boxes.csv"


def box_stats(processor) -> dict:
    with BOXES.open(encoding="utf-8", newline="") as stream:
        boxes = [r for r in csv.DictReader(stream) if r["status"] == "approved"]
    by_image: dict[str, list] = {}
    for b in boxes:
        by_image.setdefault(b["image_id"], []).append([float(b[k]) for k in ("x0", "y0", "x1", "y1")])
    stats = {}
    for row in image_rows():
        w, h = int(row["width"]), int(row["height"])
        bs = by_image.get(row["image_id"], [])
        union_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in bs)  # overlap counted twice: an upper bound
        cx = sum((x0 + x1) / 2 * (x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in bs) / max(union_area, 1e-9)
        cy = sum((y0 + y1) / 2 * (x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in bs) / max(union_area, 1e-9)
        left, top, right, bottom = crop_box_in_original(w, h, processor)
        half = (right - left) / 2
        off = math.hypot(cx - (left + right) / 2, cy - (top + bottom) / 2) / half if bs else 0.0
        stats[row["image_id"]] = {"image_id": row["image_id"], "row_index": row["row_index"], "width": w, "height": h,
                                  "aspect_ratio": w / h, "n_boxes": len(bs),
                                  "target_area_fraction": min(union_area / (w * h), 1.0) if bs else None,
                                  "target_offset_from_crop_centre": off}
    return stats


RULES = [
    ("first_manifest_image", lambda s: True, lambda s: -s["row_index"]),
    ("second_manifest_image", lambda s: True, lambda s: -s["row_index"]),
    ("most_landscape", lambda s: True, lambda s: s["aspect_ratio"]),
    ("most_portrait", lambda s: True, lambda s: -s["aspect_ratio"]),
    ("most_square", lambda s: True, lambda s: -abs(math.log(s["aspect_ratio"]))),
    ("smallest_target", lambda s: s["n_boxes"] > 0, lambda s: -s["target_area_fraction"]),
    ("off_centre_target", lambda s: s["n_boxes"] > 0, lambda s: s["target_offset_from_crop_centre"]),
]


def select(stats: dict) -> dict:
    chosen, picks = set(), []
    for name, eligible, key in RULES:
        pool = [s for s in stats.values() if eligible(s) and s["image_id"] not in chosen]
        best = max(pool, key=lambda s: (key(s), -s["row_index"]))
        chosen.add(best["image_id"])
        picks.append({"criterion": name, **best})
    picks.sort(key=lambda p: p["row_index"])
    return {"purpose": "CLIP Vision smoke set (deterministic; manifest and approved boxes only)",
            "created_utc": utc_now(), "source": "data/images.csv", "source_sha256": sha256_file(EXP / "data" / "images.csv"),
            "boxes": str(BOXES), "boxes_sha256": sha256_file(BOXES), "rules": [r[0] for r in RULES],
            "ids": [p["image_id"] for p in picks], "picks": picks}


def main() -> int:
    processor = load_models(load_settings("cpu"))["processor"]
    selection = select(box_stats(processor))
    path = EXP / "config" / "smoke_set.json"
    if path.exists():
        if read_json(path)["ids"] != selection["ids"]:
            raise RuntimeError("existing smoke_set.json disagrees with the deterministic selection")
        print("verified", selection["ids"])
        return 0
    write_json(path, selection)
    for p in selection["picks"]:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
