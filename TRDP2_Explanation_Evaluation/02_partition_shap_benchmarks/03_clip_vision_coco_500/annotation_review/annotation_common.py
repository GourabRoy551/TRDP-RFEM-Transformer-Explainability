"""Shared paths and geometry for the pointing-game annotation tools (no SHAP, no model).

The CLIP centre crop is computed from the cached ``openai/clip-vit-base-patch32``
preprocessor settings (resize shortest edge to 224, centre crop 224x224) with the same
rule the reference experiment used for its crop box, so a box can be checked against the
region CLIP actually sees. Everything here works on original-image pixel coordinates.
"""

from __future__ import annotations

import csv
from pathlib import Path

METRICS_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = METRICS_ROOT.parent
SHAP_PROJECT = EXPERIMENT_ROOT / "clip_vision_shap_500"
IMAGES_CSV = SHAP_PROJECT / "data" / "images.csv"
MANIFEST_CSV = EXPERIMENT_ROOT / "dataset_manifest.csv"
ANNOTATIONS_DIR = METRICS_ROOT / "annotations"
BOXES_CSV = ANNOTATIONS_DIR / "pointing_game_boxes.csv"
REVIEW_DIR = ANNOTATIONS_DIR / "review"
COCO_INSTANCES = EXPERIMENT_ROOT / "dataset_source" / "annotations" / "instances_val2017.json"

BOX_COLUMNS = ["image_id", "box_id", "target_object", "x0", "y0", "x1", "y1", "status", "note"]
FROZEN_IMAGES_CSV_SHA256 = "114e2d9cf13b8ec3b418d357b2193779c5ed968443e6fc4f8fff8c874c916c19"  # Phase 2
CLIP_SHORTEST_EDGE = 224
CLIP_CROP = 224


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def load_images() -> list[dict[str, str]]:
    """The 500 frozen images in selection order (image_id, image_path, width, height, sha256)."""
    return read_csv(IMAGES_CSV)[1]


def image_file(row: dict[str, str]) -> Path:
    return (IMAGES_CSV.parent.parent / row["image_path"]).resolve()


def clip_crop_box(width: int, height: int) -> tuple[float, float, float, float]:
    """Region of the original image kept by resize-shortest-edge + centre crop (x0, y0, x1, y1)."""
    short, long = min(width, height), max(width, height)
    new_long = int(CLIP_SHORTEST_EDGE * long / short)
    resized_w, resized_h = (new_long, CLIP_SHORTEST_EDGE) if width >= height else (CLIP_SHORTEST_EDGE, new_long)
    scale_x, scale_y = resized_w / width, resized_h / height
    left = (resized_w - CLIP_CROP) // 2
    top = (resized_h - CLIP_CROP) // 2
    return (left / scale_x, top / scale_y, (left + CLIP_CROP) / scale_x, (top + CLIP_CROP) / scale_y)


def intersection(box, crop) -> tuple[float, float, float, float] | None:
    """Positive-area intersection of two (x0, y0, x1, y1) boxes, else None."""
    x0, y0 = max(box[0], crop[0]), max(box[1], crop[1])
    x1, y1 = min(box[2], crop[2]), min(box[3], crop[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
