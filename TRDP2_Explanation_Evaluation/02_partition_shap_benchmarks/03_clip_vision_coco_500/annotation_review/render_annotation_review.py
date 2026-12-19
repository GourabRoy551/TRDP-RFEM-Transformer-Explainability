"""Render review sheets for annotations/pointing_game_boxes.csv (no SHAP information).

For each page of 25 images (selection order) this writes review/page_NN/:
  page_NN_sheet.png            5x5 contact sheet
  <image_id>_review.png        one larger figure per image
Each figure shows the original image, the CLIP centre crop (dashed cyan), the target
description, and every box with its box_id and status. Re-run after editing the CSV.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from annotation_common import BOXES_CSV, REVIEW_DIR, clip_crop_box, image_file, load_images, read_csv  # noqa: E402

PAGE_SIZE = 25
BOX_COLORS = {"draft": "#ffd400", "approved": "#00e676", "rejected": "#ff1744"}
CROP_COLOR = "#00e5ff"


def draw(axis: plt.Axes, image: dict[str, str], boxes: list[dict[str, str]], detailed: bool) -> None:
    with Image.open(image_file(image)) as handle:
        axis.imshow(handle.convert("RGB"))
    width, height = int(image["width"]), int(image["height"])
    x0, y0, x1, y1 = clip_crop_box(width, height)
    axis.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=CROP_COLOR,
                                     linestyle=(0, (5, 3)), linewidth=1.6 if detailed else 1.0))
    line, font = (2.4, 10) if detailed else (1.4, 6.5)
    for box in boxes:
        bx0, by0, bx1, by1 = (float(box[k]) for k in ("x0", "y0", "x1", "y1"))
        color = BOX_COLORS.get(box["status"], "#ffffff")
        axis.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor=color, linewidth=line))
        label = f"#{box['box_id']}" + (f" ({bx0:.0f},{by0:.0f})-({bx1:.0f},{by1:.0f})" if detailed else "")
        axis.text(bx0 + 2, by0 + 2, label, color="black", fontsize=font, va="top", ha="left",
                  bbox={"facecolor": color, "edgecolor": "none", "pad": 1.2, "alpha": 0.9})
    target = boxes[0]["target_object"] if boxes else "NO BOX"
    statuses = sorted({b["status"] for b in boxes})
    title = f"{image['image_id']}  |  target: {target}  |  {len(boxes)} box(es), {'/'.join(statuses)}"
    if not detailed:
        title = f"{image['image_id'].removeprefix('COCO_')}\n{target}"
    axis.set_title(title, fontsize=11 if detailed else 7)
    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)
    axis.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render pointing-game review sheets.")
    parser.add_argument("--pages", type=int, nargs="*", help="only these page numbers (1-based)")
    args = parser.parse_args()
    images = load_images()
    boxes: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(BOXES_CSV)[1]:
        boxes[row["image_id"]].append(row)
    pages = math.ceil(len(images) / PAGE_SIZE)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for page in range(1, pages + 1):
        if args.pages and page not in args.pages:
            continue
        chunk = images[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
        folder = REVIEW_DIR / f"page_{page:02d}"
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        figure, axes = plt.subplots(5, 5, figsize=(20, 20))
        for axis, image in zip(axes.flat, chunk):
            draw(axis, image, boxes[image["image_id"]], detailed=False)
        for axis in list(axes.flat)[len(chunk):]:
            axis.axis("off")
        first, last = (page - 1) * PAGE_SIZE + 1, (page - 1) * PAGE_SIZE + len(chunk)
        figure.suptitle(f"Pointing-game boxes, page {page}/{pages} (images {first}-{last}).  Yellow = draft, "
                        f"green = approved, red = rejected; dashed cyan = CLIP centre crop.  No SHAP shown.", fontsize=13)
        figure.tight_layout(rect=(0, 0, 1, 0.98))
        figure.savefig(folder / f"page_{page:02d}_sheet.png", dpi=90)
        plt.close(figure)
        for image in chunk:
            figure, axis = plt.subplots(figsize=(9, 9 * int(image["height"]) / int(image["width"]) + 0.6))
            draw(axis, image, boxes[image["image_id"]], detailed=True)
            figure.tight_layout()
            figure.savefig(folder / f"{image['image_id']}_review.png", dpi=90)
            plt.close(figure)
        print(f"page {page:02d}: {len(chunk)} images -> {folder}")


if __name__ == "__main__":
    main()
