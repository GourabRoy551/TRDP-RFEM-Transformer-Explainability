"""List the draft targets most likely to need an author decision (no SHAP information).

Writes annotations/review/review_priority.csv. Reasons:
  - target boxes cover >= 70 % of the CLIP centre crop (a hit would be nearly automatic);
  - 6 or more boxes (crowd / group);
  - target weight share < 0.50 (a competing category, named as runner-up);
  - "dining table" chosen as the target;
  - manual draft.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from annotation_common import BOXES_CSV, REVIEW_DIR, clip_crop_box, load_images, read_csv  # noqa: E402

PAGE_SIZE = 25
COVERAGE_LIMIT = 0.70


def crop_coverage(boxes: list[tuple[float, float, float, float]], crop: tuple[float, float, float, float]) -> float:
    """Fraction of the crop covered by the union of the boxes (1-px raster)."""
    x0, y0, x1, y1 = crop
    width, height = int(round(x1 - x0)), int(round(y1 - y0))
    mask = np.zeros((height, width), dtype=bool)
    for bx0, by0, bx1, by1 in boxes:
        c0, r0 = max(0, int(np.floor(bx0 - x0))), max(0, int(np.floor(by0 - y0)))
        c1, r1 = min(width, int(np.ceil(bx1 - x0))), min(height, int(np.ceil(by1 - y0)))
        if c0 < c1 and r0 < r1:
            mask[r0:r1, c0:c1] = True
    return float(mask.mean())


def main() -> None:
    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(BOXES_CSV)[1]:
        by_image[row["image_id"]].append(row)
    out = []
    for rank, image in enumerate(load_images(), start=1):
        boxes = by_image[image["image_id"]]
        first = boxes[0]
        coords = [tuple(float(b[k]) for k in ("x0", "y0", "x1", "y1")) for b in boxes]
        coverage = crop_coverage(coords, clip_crop_box(int(image["width"]), int(image["height"])))
        share_match = re.search(r"target weight share ([0-9.]+)", first["note"])
        share = float(share_match.group(1)) if share_match else None
        runner = re.search(r"runner-up (.+?) \(weight share", first["note"])
        reasons = []
        if coverage >= COVERAGE_LIMIT:
            reasons.append(f"boxes cover {coverage:.0%} of the CLIP crop (near-automatic hit; consider a tighter or different target)")
        if len(boxes) >= 6:
            reasons.append(f"{len(boxes)} boxes (crowd/group; consider keeping only the main instances)")
        if share is not None and share < 0.5:
            reasons.append(f"target weight share {share:.2f} < 0.50 (competing object)")
        if first["target_object"].startswith("dining table"):
            reasons.append("dining table chosen (food/tableware may be the intended target)")
        if "manual draft" in first["note"]:
            reasons.append("manual draft (no COCO annotation)")
        if reasons:
            out.append({
                "selection_rank": rank, "page": (rank - 1) // PAGE_SIZE + 1, "image_id": image["image_id"],
                "target_object": first["target_object"], "boxes": len(boxes), "crop_coverage": f"{coverage:.2f}",
                "target_weight_share": "" if share is None else f"{share:.2f}",
                "runner_up": runner.group(1) if runner else "", "reasons": "; ".join(reasons),
            })
    path = REVIEW_DIR / "review_priority.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    counts = defaultdict(int)
    for row in out:
        for key in ("cover", "boxes (crowd", "weight share", "dining table", "manual"):
            counts[key] += key in row["reasons"]
    print(f"{len(out)} priority images -> {path}; by reason: {dict(counts)}")


if __name__ == "__main__":
    main()
