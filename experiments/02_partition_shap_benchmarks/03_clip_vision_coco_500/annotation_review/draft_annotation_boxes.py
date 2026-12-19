"""Draft one pointing-game target per image from the official COCO val2017 instance boxes.

No SHAP output exists or is read. The rule is fixed before any review image is rendered:

  1. Candidates: the image's COCO instance annotations with iscrowd = 0 (crowd regions are
     used only if the image has no other annotation).
  2. Each annotation gets weight = COCO mask area x (fraction of its box inside the CLIP
     centre crop), so objects CLIP cannot see do not count.
  3. Target category = the category with the largest summed weight (ties: lower category id).
     This is the visually dominant object or coherent group of same-category instances.
  4. Boxes = every instance of that category whose mask area is at least 10 % of the
     category's largest instance (small background instances are not part of the target).
     Each box is the COCO bbox (x, y, w, h) -> (x0, y0, x1, y1), clipped to the image.
  5. Images with no usable COCO annotation are drafted by hand from the original image and
     listed in annotations/manual_draft_boxes.csv (same columns); the script stops until
     every such image has a manual draft.

Every row is written with status = draft. Approval is a human step.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_common import (  # noqa: E402
    ANNOTATIONS_DIR,
    BOX_COLUMNS,
    BOXES_CSV,
    COCO_INSTANCES,
    area,
    clip_crop_box,
    intersection,
    load_images,
    read_csv,
)

MANUAL_CSV = ANNOTATIONS_DIR / "manual_draft_boxes.csv"
MIN_INSTANCE_SHARE = 0.10


def fmt(value: float) -> str:
    return f"{value:.2f}"


def draft_from_coco(anns: list[dict], categories: dict[int, str], width: int, height: int) -> tuple[list[dict], str] | None:
    crop = clip_crop_box(width, height)
    pool = [a for a in anns if not a.get("iscrowd")] or [a for a in anns if a.get("iscrowd")]
    scored = []
    for ann in pool:
        x, y, w, h = ann["bbox"]
        box = (max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h))
        if area(box) <= 0:
            continue
        visible = intersection(box, crop)
        frac = area(visible) / area(box) if visible else 0.0
        scored.append({"ann": ann, "box": box, "visible": frac, "weight": float(ann["area"]) * frac})
    totals: dict[int, float] = defaultdict(float)
    for item in scored:
        totals[item["ann"]["category_id"]] += item["weight"]
    ranking = sorted((cid for cid in totals if totals[cid] > 0), key=lambda cid: (-totals[cid], cid))
    if not ranking:
        return None
    target = ranking[0]
    members = [item for item in scored if item["ann"]["category_id"] == target]
    largest = max(float(item["ann"]["area"]) for item in members)
    kept = sorted(
        (item for item in members if float(item["ann"]["area"]) >= MIN_INSTANCE_SHARE * largest),
        key=lambda item: (-float(item["ann"]["area"]), item["ann"]["id"]),
    )
    name = categories[target]
    target_object = name if len(kept) == 1 else f"{name} ({len(kept)} instances)"
    total = sum(totals.values())
    runner = (f"runner-up {categories[ranking[1]]} (weight share {totals[ranking[1]] / total:.2f})"
              if len(ranking) > 1 else "no other category in the crop")
    rows = []
    for box_id, item in enumerate(kept, start=1):
        ann = item["ann"]
        note = (f"draft from COCO instances_val2017 ann_id={ann['id']}{' (crowd)' if ann.get('iscrowd') else ''}; "
                f"mask_area={float(ann['area']):.0f}; box_in_crop={item['visible']:.2f}")
        if box_id == 1:
            note += f"; target weight share {totals[target] / total:.2f}; {runner}"
        rows.append({"box_id": box_id, "target_object": target_object, "box": item["box"], "note": note})
    return rows, name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite-draft", action="store_true", help="replace an existing all-draft CSV")
    args = parser.parse_args()
    if BOXES_CSV.exists():
        _, existing = read_csv(BOXES_CSV)
        if any(row["status"] != "draft" for row in existing):
            raise RuntimeError(f"{BOXES_CSV} contains reviewed rows; refusing to overwrite human work.")
        if not args.overwrite_draft:
            raise FileExistsError(f"{BOXES_CSV} exists; pass --overwrite-draft to regenerate the drafts.")

    coco = json.loads(COCO_INSTANCES.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    coco_images = {img["id"]: img for img in coco["images"]}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    manual: dict[str, list[dict[str, str]]] = defaultdict(list)
    if MANUAL_CSV.exists():
        for row in read_csv(MANUAL_CSV)[1]:
            manual[row["image_id"]].append(row)

    out, needs_manual, sources = [], [], defaultdict(int)
    for image in load_images():
        image_id, width, height = image["image_id"], int(image["width"]), int(image["height"])
        coco_id = int(image_id.removeprefix("COCO_"))
        meta = coco_images.get(coco_id)
        if meta is None or (meta["width"], meta["height"]) != (width, height):
            raise RuntimeError(f"{image_id}: COCO metadata missing or size differs from the frozen image list.")
        drafted = draft_from_coco(anns_by_image.get(coco_id, []), categories, width, height)
        if image_id in manual:
            sources["manual"] += 1
            for row in manual[image_id]:
                out.append({**{k: row[k] for k in BOX_COLUMNS}, "status": "draft"})
            continue
        if drafted is None:
            needs_manual.append(f"{image_id} ({image['image_path']}, {width}x{height}, "
                                f"{len(anns_by_image.get(coco_id, []))} COCO annotations)")
            continue
        sources["coco"] += 1
        for row in drafted[0]:
            x0, y0, x1, y1 = row["box"]
            out.append({"image_id": image_id, "box_id": row["box_id"], "target_object": row["target_object"],
                        "x0": fmt(x0), "y0": fmt(y0), "x1": fmt(x1), "y1": fmt(y1), "status": "draft", "note": row["note"]})
    if needs_manual:
        print("Images needing a manual draft in annotations/manual_draft_boxes.csv:")
        print("\n".join(f"  {line}" for line in needs_manual))
        raise SystemExit(2)

    with BOXES_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BOX_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    targets = defaultdict(int)
    for row in out:
        if str(row["box_id"]) == "1":
            targets[row["target_object"].split(" (")[0]] += 1
    print(f"wrote {BOXES_CSV} with {len(out)} draft boxes for {sources['coco'] + sources['manual']} images "
          f"({sources['coco']} from COCO, {sources['manual']} manual)")
    print("targets: " + ", ".join(f"{k} {v}" for k, v in sorted(targets.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
