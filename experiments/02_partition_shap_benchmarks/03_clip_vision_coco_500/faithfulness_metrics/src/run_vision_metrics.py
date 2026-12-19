"""Deletion AUC, insertion AUC, AOPC and pointing game (15 px and strict 0 px) for the 500-image CLIP vision patch SHAP.

Port of ``clip_vision_shap_faithfulness_metrics/src/run_vision_metrics.py``. Metric
definitions are unchanged (``vision_metrics.py`` is a byte-identical copy). Steps, every
gate must pass before any metric file is written:
  1. load the stored 7x7 patch SHAP maps (shap_arrays.npz), check them against
     patch_shap_values.csv, and rebuild the |SHAP| ranking; it must equal the stored
     abs_rank and, wherever the |SHAP| and signed top-k selections coincide, the patches
     the source faithfulness evaluation selected; the source run's own gates must have passed;
  2. load the approved, frozen pointing boxes (SHA-256 checked, every image approved);
  3. rebuild each 224x224 input and its blurred background with the source code, load the
     frozen CLIP vision encoder, and require the original and fully blurred scores to
     reproduce the stored ones;
  4. score the 50-step deletion and insertion sequences; their end points (and their
     10/20/30/50 % points where the selections coincide) must reproduce the stored scores;
  5. compute DAUC, IAUC, AOPC and the pointing hits per image; write the per-image CSV,
     curve points, the five-row summary table and the (paginated) figures.
No SHAP value is recomputed, CLIP is neither trained nor modified (parameter checksum),
and nothing inside the source experiment is written (it is hashed before and after).

Changes from the reference: five-row table (strict pointing added as a row), frozen-box
and no-exclusion gates, source-run gate check, faithfulness cross-check limited to images
where |SHAP| and signed rankings select the same patches (identical to the reference when
all patch values are >= 0, as in its 10 images), patch-centre mapping moved to
pointing_geometry.py (same arithmetic), paginated per-image figures, 500-image paths, and
command-line options to score a separate (e.g. smoke) SHAP run into a separate output folder;
the defaults are the final run (config.json) and outputs/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # rfem: shap must be imported before torch (pyarrow DLL issue); run_shap imports both
    import shap  # noqa: F401
except ImportError:
    pass

import numpy as np  # noqa: E402

from source_link import OUTPUT_DIR, ROOT, SOURCE_ROOT, file_hashes, load_own_config  # noqa: E402
from vision_metrics import (  # noqa: E402
    aopc,
    clip_box,
    curve_auc,
    deletion_images,
    fraction_count,
    insertion_images,
    pointing_hit,
    rank_patches,
)
from pointing_geometry import patch_centre  # noqa: E402
import run_shap  # noqa: E402  (source orchestration module: load_config, load_images, BatchedScorer)
from model_wrapper import ClipImageSimilarity, choose_device, load_model_and_processor, load_rgb, prepare_model_input  # noqa: E402
from patch_aggregation import box_blur  # noqa: E402


LOG_PATH = OUTPUT_DIR / "run.log"
PLOTS_DIR = OUTPUT_DIR / "plots"
REVIEW_STATUSES = {"approved"}
TABLE_ROWS = (
    "Deletion AUC ↓",
    "Insertion AUC ↑",
    "AOPC ↑",
    "Pointing/Localization Accuracy, 15 px ↑",
    "Pointing Accuracy, strict 0 px ↑",
)
TABLE_COLUMN = "CLIP Vision"


def images_dir(own: dict[str, Any]) -> Path:
    return SOURCE_ROOT / own.get("source_images_dir", "data/images")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


CURRENT_LOG: Path | None = None  # set by main() for each run; None = LOG_PATH


def log(message: str) -> None:
    line = f"[{utc_now()}] {message}"
    print(line, flush=True)
    with (CURRENT_LOG or LOG_PATH).open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, value: Any) -> None:
    """JSON with NumPy scalars converted to Python values."""
    path.write_text(json.dumps(value, indent=2, default=lambda item: item.item()), encoding="utf-8")


def fraction_label(fraction: float) -> str:
    return f"f{int(round(fraction * 100)):02d}"


# ------------------------------------------------------------------ pointing game

def find_localization_annotations(own: dict[str, Any], source_config: dict[str, Any]) -> dict[str, Any]:
    """Look for ground-truth boxes / masks in the image list and next to the images."""
    settings = own["pointing_game"]
    image_list = SOURCE_ROOT / source_config["input_path"]
    with image_list.open("r", encoding="utf-8-sig", newline="") as stream:
        columns = list(csv.DictReader(stream).fieldnames or [])
    keyword_columns = [c for c in columns if any(k in c.lower() for k in settings["annotation_keywords"])]
    candidates = []
    for folder in (images_dir(own), SOURCE_ROOT / "data"):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in settings["annotation_extensions"] and path != image_list:
                candidates.append(str(path))
    return {
        "image_list_columns": columns,
        "annotation_like_columns": keyword_columns,
        "annotation_like_files": candidates,
        "folders_searched": [str(images_dir(own)), str(SOURCE_ROOT / "data")],
        "available": bool(keyword_columns or candidates),
    }


def load_author_boxes(own: dict[str, Any], image_ids: list[str]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Approved boxes per image; refuses to run unless every row is approved and the CSV is the frozen one."""
    path = ROOT / own["pointing_game"]["boxes_path"]
    rows = read_csv(path)
    statuses = sorted({row["status"] for row in rows})
    unknown_images = sorted({row["image_id"] for row in rows} - set(image_ids))
    boxes: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["status"] == "approved":
            boxes.setdefault(row["image_id"], []).append(
                {"target": row["target_object"], "box": tuple(float(row[key]) for key in ("x0", "y0", "x1", "y1"))}
            )
    excluded = sorted({row["image_id"] for row in rows if row["status"] == "excluded"} - set(boxes))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {
        "boxes_path": str(path),
        "boxes_sha256": digest,
        "box_rows": len(rows),
        "statuses": statuses,
        "approved_images": sorted(boxes, key=image_ids.index),
        "excluded_images": excluded,
        "all_rows_reviewed": set(statuses) <= REVIEW_STATUSES,
        "every_image_reviewed": set(boxes) | set(excluded) == set(image_ids) and not unknown_images,
        "one_target_per_image": all(len({item["target"] for item in items}) == 1 for items in boxes.values()),
        "no_image_excluded": not excluded and set(boxes) == set(image_ids),
        "csv_matches_frozen_sha256": digest == own["pointing_game"].get("boxes_sha256"),
    }
    return boxes, info


# ------------------------------------------------------------------ outputs

def table_values(summary: dict[str, Any]) -> dict[str, float]:
    return {
        TABLE_ROWS[0]: summary["deletion_auc"],
        TABLE_ROWS[1]: summary["insertion_auc"],
        TABLE_ROWS[2]: summary["aopc"],
        TABLE_ROWS[3]: summary["pointing_game"],
        TABLE_ROWS[4]: summary["pointing_game_no_tolerance"],
    }


def write_tables(summary: dict[str, Any], n_images: int, output_dir: Path | None = None) -> None:
    """summary_table.{csv,md,tex}: the five result metrics (simple unweighted means over images)."""
    output_dir = OUTPUT_DIR if output_dir is None else output_dir  # resolved at call time
    raw = table_values(summary)
    hits, strict_hits, pointed = summary["pointing_game_hits"], summary["pointing_game_hits_no_tolerance"], summary["pointing_game_images"]
    shown = {
        TABLE_ROWS[0]: f"{raw[TABLE_ROWS[0]]:.4f}",
        TABLE_ROWS[1]: f"{raw[TABLE_ROWS[1]]:.4f}",
        TABLE_ROWS[2]: f"{raw[TABLE_ROWS[2]]:.4f}",
        TABLE_ROWS[3]: f"{raw[TABLE_ROWS[3]]:.4f} ({hits}/{pointed})",
        TABLE_ROWS[4]: f"{raw[TABLE_ROWS[4]]:.4f} ({strict_hits}/{pointed})",
    }
    write_csv(output_dir / "summary_table.csv", [{"Metric": name, TABLE_COLUMN: raw[name]} for name in TABLE_ROWS])
    tolerance = summary["pointing_game_tolerance_px"]
    markdown = [
        "# CLIP Vision: patch-level SHAP explanation metrics (500 COCO val2017 images)",
        "",
        f"CLIP ViT-B/32 image encoder, {n_images} COCO val2017 images, stored 7×7 patch-level Partition SHAP values.",
        "Values are simple unweighted means over the images.",
        "",
        f"| Metric | {TABLE_COLUMN} |",
        "|---|---|",
        *[f"| {name} | {shown[name]} |" for name in TABLE_ROWS],
        "",
        "**Target score.** f = cosine similarity between the CLIP image embedding of the perturbed 224×224 input and",
        "that of the original input (the explained output of the source experiment; the original scores 1).",
        "**Ranking.** The 49 patches (32×32 px) by |SHAP| descending, ties by patch index.",
        "**Masking.** A removed patch is replaced by the 128×128 box-blurred image, the background SHAP itself used.",
        "",
        "- **Deletion AUC**: blur the top-ranked patches one at a time (k = 0…49) and take the trapezoidal area under",
        "  f against the fraction of patches removed (0–1). Starts at f(original) = 1, ends at f(fully blurred).",
        "- **Insertion AUC**: start from the fully blurred image and restore the top-ranked patches one at a time; area",
        "  under f against the fraction restored. Starts at f(fully blurred), ends at 1.",
        "- **AOPC**: mean of f(original) − f(top-k patches blurred) at k = 10/20/30/50 % of the patches",
        "  (5, 10, 15, 25 patches).",
        f"- **Pointing/Localization Accuracy, {tolerance:g} px**: {hits} of {pointed} images are hits. A hit means the centre of the",
        f"  highest-|SHAP| patch falls inside a box of the image's target object (clipped to the CLIP crop), enlarged by {tolerance:g} px.",
        f"- **Pointing Accuracy, strict 0 px**: the same rule without tolerance ({strict_hits} of {pointed}).",
        "",
        "The target boxes were drafted from the COCO instance annotations and approved by the author before SHAP was run;",
        "they are author-approved targets, not benchmark ground truth. The explained score is image-only, so pointing",
        "measures whether the most important patch lies on the main object, not class-specific localization.",
        "",
        f"Fully blurred scores range {summary['fully_blurred_min']:.3f}–{summary['fully_blurred_max']:.3f} "
        f"(mean {summary['fully_blurred_mean']:.3f}), so both curves stay inside [{summary['fully_blurred_min']:.3f}, 1].",
        "",
    ]
    (output_dir / "summary_table.md").write_text("\n".join(markdown), encoding="utf-8")
    latex_names = [
        "Deletion AUC $\\downarrow$",
        "Insertion AUC $\\uparrow$",
        "AOPC $\\uparrow$",
        f"Pointing / Localization Accuracy, {tolerance:g}\\,px $\\uparrow$",
        "Pointing Accuracy, strict 0\\,px $\\uparrow$",
    ]
    latex = [
        "% Generated by clip_vision_shap_500_metrics/src/run_vision_metrics.py",
        "\\begin{tabular}{lr}",
        "\\hline",
        f"Metric & {TABLE_COLUMN} \\\\",
        "\\hline",
        *[f"{label} & {shown[name]} \\\\" for label, name in zip(latex_names, TABLE_ROWS, strict=True)],
        "\\hline",
        "\\end{tabular}",
        "",
    ]
    (output_dir / "summary_table.tex").write_text("\n".join(latex), encoding="utf-8")


def faithfulness_selection_applies(order: list[int], grid: np.ndarray, k: int) -> bool:
    """True when the |SHAP| top-k equals the signed top-k the source faithfulness evaluation used."""
    signed = [int(i) for i in np.argsort(-grid.reshape(-1), kind="stable")]
    return order[:k] == signed[:k]


# ------------------------------------------------------------------ main

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Five explanation metrics for a stored CLIP vision patch-SHAP run.")
    parser.add_argument("--source-run-name", default=None, help="SHAP run to score (default: config.json source_run_name)")
    parser.add_argument("--source-outputs-root", type=Path, default=None,
                        help="folder holding values/ and evaluation/ of that run (default: <source experiment>/outputs)")
    parser.add_argument("--output-dir", type=Path, default=None, help="where to write the metric files (default: outputs/)")
    parser.add_argument("--expected-image-count", type=int, default=None, help="images the run must contain (default: config.json)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    global CURRENT_LOG
    args = parse_args([] if argv is None else list(argv))
    own = load_own_config()
    output_dir = args.output_dir if args.output_dir is not None else OUTPUT_DIR
    plots_dir = output_dir / "plots" if args.output_dir is not None else PLOTS_DIR
    CURRENT_LOG = output_dir / "run.log" if args.output_dir is not None else LOG_PATH
    output_dir.mkdir(parents=True, exist_ok=True)
    CURRENT_LOG.write_text("", encoding="utf-8")
    started = time.perf_counter()
    run_name = args.source_run_name or own["source_run_name"]
    outputs_root = args.source_outputs_root if args.source_outputs_root is not None else SOURCE_ROOT / "outputs"
    source_config = run_shap.load_config(SOURCE_ROOT / "config.json")
    values_dir = outputs_root / "values" / run_name
    evaluation_dir = outputs_root / "evaluation" / run_name
    stored_config = json.loads((values_dir / "config.json").read_text(encoding="utf-8"))
    source_gates = json.loads((evaluation_dir / "gates.json").read_text(encoding="utf-8"))
    image_folder = images_dir(own)
    source_before, images_before = file_hashes(SOURCE_ROOT), file_hashes(image_folder)
    run_outputs_before = (file_hashes(values_dir), file_hashes(evaluation_dir))
    tolerance = float(own["rescore_tolerance"])
    fractions = [float(value) for value in own["aopc_fractions"]]
    patch_size, blur_kernel = int(stored_config["patch_size"]), int(stored_config["blur_kernel"])
    expected = int(args.expected_image_count if args.expected_image_count is not None else own["expected_image_count"])
    log(f"source run: {values_dir} ({len(source_before)} source files, {len(images_before)} image files hashed); "
        f"metric outputs: {output_dir}")

    checks: dict[str, bool] = {
        "source_config_matches_stored_run": all(
            source_config[key] == stored_config[key] for key in ("model_name", "blur_kernel", "patch_size", "max_evals", "faithfulness_fractions")
        ),
        "aopc_fractions_equal_source_faithfulness_fractions": fractions == [float(v) for v in stored_config["faithfulness_fractions"]],
        "source_run_gates_passed": bool(source_gates.get("passed")),
    }

    # ---- stored SHAP maps, ranking and the source faithfulness selections
    all_images = run_shap.load_images(SOURCE_ROOT / source_config["input_path"], check_hashes=True)
    arrays = np.load(values_dir / "shap_arrays.npz")
    summaries = {row["image_id"]: row for row in read_csv(values_dir / "image_summary.csv")}
    images = [item for item in all_images if item["image_id"] in summaries]  # the run's images, frozen order
    checks["source_run_images_are_frozen_images"] = len(images) == len(summaries)
    patch_table: dict[str, list[dict[str, str]]] = {}
    for row in read_csv(values_dir / "patch_shap_values.csv"):
        patch_table.setdefault(row["image_id"], []).append(row)
    stored_faith = {(row["image_id"], float(row["fraction"])): row for row in read_csv(evaluation_dir / "faithfulness.csv")}
    checks["all_images_with_stored_shap"] = len(images) == expected and all(f"{item['image_id']}_patch_shap" in arrays for item in images)

    grids, orders, diagnostics = {}, {}, {}
    for item in images:
        image_id = item["image_id"]
        grid = np.asarray(arrays[f"{image_id}_patch_shap"], dtype=np.float64)
        rows = sorted(patch_table[image_id], key=lambda row: int(row["patch_index"]))
        order = rank_patches(grid)
        stored_abs_rank = [int(row["abs_rank"]) for row in rows]
        my_rank = [0] * grid.size
        for position, index in enumerate(order):
            my_rank[index] = position + 1
        applies = {f: faithfulness_selection_applies(order, grid, fraction_count(f, grid.size)) for f in fractions}
        selections_match = all(
            [int(v) for v in stored_faith[(image_id, fraction)]["selected_patches"].split()] == order[: fraction_count(fraction, grid.size)]
            for fraction in fractions if applies[fraction]
        )
        grids[image_id], orders[image_id] = grid, order
        diagnostics[image_id] = {
            "npz_equals_csv": float(np.max(np.abs(grid.reshape(-1) - np.asarray([float(row["shap_value"]) for row in rows])))) == 0.0,
            "ranking_equals_stored_abs_rank": my_rank == stored_abs_rank,
            "ranking_equals_stored_faithfulness_selection": selections_match,
            "all_patch_shap_nonnegative": bool(np.all(grid >= 0)),
            "faithfulness_crosscheck_fractions": [f for f in fractions if applies[f]],
        }
    for name in ("npz_equals_csv", "ranking_equals_stored_abs_rank", "ranking_equals_stored_faithfulness_selection"):
        checks[f"all_images_{name}"] = all(result[name] for result in diagnostics.values())
    nonnegative = sum(result["all_patch_shap_nonnegative"] for result in diagnostics.values())
    crosschecked = sum(len(result["faithfulness_crosscheck_fractions"]) == len(fractions) for result in diagnostics.values())
    log("stored SHAP maps and ranking: " + ", ".join(f"{k}={v}" for k, v in checks.items() if k.startswith("all_images"))
        + f"; {nonnegative}/{len(images)} images have only non-negative patch SHAP; "
          f"{crosschecked}/{len(images)} cross-checked against stored faithfulness at all fractions")

    pointing = find_localization_annotations(own, source_config)
    if pointing["available"]:
        raise RuntimeError(f"Unexpected annotation-like data next to the source images {pointing}; check before scoring.")
    author_boxes, box_info = load_author_boxes(own, [item["image_id"] for item in all_images])  # full frozen CSV
    pointing["author_boxes"] = box_info
    log(f"pointing game: {box_info['box_rows']} approved boxes for {len(box_info['approved_images'])} frozen images "
        f"(CSV sha256 {box_info['boxes_sha256'][:16]}..., frozen={box_info['csv_matches_frozen_sha256']})")
    for name in ("all_rows_reviewed", "every_image_reviewed", "one_target_per_image", "no_image_excluded", "csv_matches_frozen_sha256"):
        checks[f"pointing_boxes_{name}"] = box_info[name]
    tolerance_px = float(own["pointing_game"]["tolerance_px"])
    strict_px = float(own["pointing_game"].get("strict_tolerance_px", 0.0))
    if not all(checks.values()):
        save_json(output_dir / "checks.json", {"gate_passed": False, "checks": checks, "images": diagnostics})
        raise RuntimeError("Pre-scoring gate failed; see outputs/checks.json.")

    # ---- frozen CLIP vision encoder, source input preparation and blur background
    import torch

    device = choose_device(str(source_config.get("device", "auto")))
    torch.manual_seed(int(source_config["seed"]))
    model, processor = load_model_and_processor(source_config["model_name"], device, local_files_only=True)
    checks["model_in_eval_mode"] = not model.training
    parameters_before = sum(float(parameter.detach().double().sum()) for parameter in model.parameters())
    scorer = ClipImageSimilarity(model, processor, device)
    batched = run_shap.BatchedScorer(scorer, int(source_config["batch_size"]))

    curves: dict[str, dict[str, np.ndarray]] = {}
    per_image, curve_rows, errors = [], [], {}
    crop_boxes: dict[str, list[tuple[float, float, float, float]]] = {}
    points: dict[str, tuple[float, float]] = {}
    for position, item in enumerate(images, start=1):
        image_id = item["image_id"]
        pil = load_rgb(str(item["path"]))
        model_input = prepare_model_input(pil, processor)
        blurred = box_blur(model_input, blur_kernel)
        scorer.set_reference(model_input)
        score = float(scorer(model_input[None])[0, 0])
        blurred_score = float(scorer(blurred[None])[0, 0])
        grid, order = grids[image_id], orders[image_id]
        deletion = batched(deletion_images(model_input, blurred, order, grid.shape, patch_size)).reshape(-1)
        insertion = batched(insertion_images(model_input, blurred, order, grid.shape, patch_size)).reshape(-1)
        stored = summaries[image_id]
        ks = [fraction_count(fraction, grid.size) for fraction in fractions]
        applicable = [(k, f) for k, f in zip(ks, fractions, strict=True) if f in diagnostics[image_id]["faithfulness_crosscheck_fractions"]]
        errors[image_id] = {
            "original_vs_stored": abs(score - float(stored["score"])),
            "fully_blurred_vs_stored": abs(blurred_score - float(stored["fully_blurred_score"])),
            "deletion_start_vs_original": abs(deletion[0] - score),
            "deletion_end_vs_fully_blurred": abs(deletion[-1] - blurred_score),
            "insertion_start_vs_fully_blurred": abs(insertion[0] - blurred_score),
            "insertion_end_vs_original": abs(insertion[-1] - score),
            "deletion_vs_stored_comprehensiveness": max(
                (abs(deletion[k] - float(stored_faith[(image_id, f)]["comprehensiveness_score"])) for k, f in applicable), default=0.0
            ),
            "insertion_vs_stored_sufficiency": max(
                (abs(insertion[k] - float(stored_faith[(image_id, f)]["sufficiency_score"])) for k, f in applicable), default=0.0
            ),
        }
        curves[image_id] = {"deletion": deletion, "insertion": insertion}
        aopc_value, drops = aopc(score, deletion, fractions)
        top = order[0]
        crop = [float(v) for v in stored["crop_box_original"].split(";")]
        (top_row, top_col), (centre_x, centre_y), point = patch_centre(top, grid.shape, patch_size, crop)
        evaluated = image_id in author_boxes
        visible = [box for box in (clip_box(item["box"], crop) for item in author_boxes.get(image_id, [])) if box is not None]
        crop_boxes[image_id], points[image_id] = visible, point
        if evaluated and not visible:
            checks[f"pointing_{image_id}_box_inside_clip_crop"] = False
        pointing_fields = {
            "pointing_game_target": author_boxes[image_id][0]["target"] if evaluated else "",
            "pointing_game_boxes": len(visible),
            "pointing_game_hit": int(pointing_hit(point, visible, tolerance_px)) if evaluated else "NA",
            "pointing_game_hit_no_tolerance": int(pointing_hit(point, visible, strict_px)) if evaluated else "NA",
            "pointing_game_status": "evaluated (approved box)" if evaluated else "excluded by the author",
        }
        per_image.append(
            {
                "image_id": image_id,
                "original_score": score,
                "fully_blurred_score": blurred_score,
                "patches": grid.size,
                "deletion_auc": curve_auc(deletion),
                "insertion_auc": curve_auc(insertion),
                "aopc": aopc_value,
                **{f"aopc_drop_{fraction_label(f)}": drop for f, drop in zip(fractions, drops, strict=True)},
                **{f"patches_removed_{fraction_label(f)}": k for f, k in zip(fractions, ks, strict=True)},
                "max_shap_patch_index": top,
                "max_shap_patch_row": top_row,
                "max_shap_patch_col": top_col,
                "max_shap_patch_value": float(grid.reshape(-1)[top]),
                "max_shap_centre_x_model_input": centre_x,
                "max_shap_centre_y_model_input": centre_y,
                "max_shap_centre_x_original_image": point[0],
                "max_shap_centre_y_original_image": point[1],
                **pointing_fields,
                "all_patch_shap_nonnegative": int(diagnostics[image_id]["all_patch_shap_nonnegative"]),
                "faithfulness_crosscheck_fractions": len(applicable),
            }
        )
        for step in range(grid.size + 1):
            changed = order[step - 1] if step else None
            curve_rows.append(
                {
                    "image_id": image_id,
                    "step": step,
                    "fraction_of_patches": step / grid.size,
                    "patch_changed_at_step": "" if changed is None else changed,
                    "patch_abs_shap": "" if changed is None else float(abs(grid.reshape(-1)[changed])),
                    "deletion_score": float(deletion[step]),
                    "insertion_score": float(insertion[step]),
                }
            )
        if position % 25 == 0 or position == len(images):
            log(f"[{position}/{len(images)}] {image_id}: DAUC {per_image[-1]['deletion_auc']:.4f} IAUC {per_image[-1]['insertion_auc']:.4f} "
                f"AOPC {aopc_value:.4f} pointing hit {pointing_fields['pointing_game_hit']} | "
                f"max rescoring error {max(errors[image_id].values()):.1e}")

    parameters_after = sum(float(parameter.detach().double().sum()) for parameter in model.parameters())
    checks["model_parameters_unchanged"] = parameters_before == parameters_after
    for name in next(iter(errors.values())):
        checks[f"{name}_within_{tolerance:g}"] = max(result[name] for result in errors.values()) <= tolerance
    checks["source_experiment_unchanged"] = file_hashes(SOURCE_ROOT) == source_before
    checks["source_run_outputs_unchanged"] = (file_hashes(values_dir), file_hashes(evaluation_dir)) == run_outputs_before
    checks["image_folder_unchanged"] = file_hashes(image_folder) == images_before
    checks["pointing_boxes_still_frozen"] = hashlib.sha256((ROOT / own["pointing_game"]["boxes_path"]).read_bytes()).hexdigest() == own["pointing_game"]["boxes_sha256"]

    pointed = [row for row in per_image if row["pointing_game_hit"] != "NA"]
    summary = {
        "images": len(per_image),
        "deletion_auc": float(np.mean([row["deletion_auc"] for row in per_image])),
        "insertion_auc": float(np.mean([row["insertion_auc"] for row in per_image])),
        "aopc": float(np.mean([row["aopc"] for row in per_image])),
        "pointing_game": float(np.mean([row["pointing_game_hit"] for row in pointed])),
        "pointing_game_hits": int(sum(row["pointing_game_hit"] for row in pointed)),
        "pointing_game_images": len(pointed),
        "pointing_game_no_tolerance": float(np.mean([row["pointing_game_hit_no_tolerance"] for row in pointed])),
        "pointing_game_hits_no_tolerance": int(sum(row["pointing_game_hit_no_tolerance"] for row in pointed)),
        "pointing_game_tolerance_px": tolerance_px,
        "pointing_game_strict_tolerance_px": strict_px,
        "fully_blurred_mean": float(np.mean([row["fully_blurred_score"] for row in per_image])),
        "fully_blurred_min": float(np.min([row["fully_blurred_score"] for row in per_image])),
        "fully_blurred_max": float(np.max([row["fully_blurred_score"] for row in per_image])),
        "images_all_patch_shap_nonnegative": nonnegative,
        "images_faithfulness_crosschecked_all_fractions": crosschecked,
    }
    gate = all(checks.values())
    report = {
        "gate_passed": gate,
        "checks": checks,
        "summary": summary,
        "max_abs_errors": {name: max(result[name] for result in errors.values()) for name in next(iter(errors.values()))},
        "per_image_errors": errors,
        "per_image_stored_checks": diagnostics,
        "pointing_game": pointing,
        "source_run": str(values_dir),
        "source_run_name": run_name,
        "expected_image_count": expected,
        "metric_output_dir": str(output_dir),
        "model_evaluations": scorer.evaluated_images,
        "device": str(device),
        "versions": run_shap.package_versions(),
        "python_executable": sys.executable,
        "runtime_seconds": time.perf_counter() - started,
        "completed_at_utc": utc_now(),
    }
    save_json(output_dir / "checks.json", report)
    if not gate:
        raise RuntimeError(f"Gate failed ({[k for k, v in checks.items() if not v]}); metric files were not written.")

    write_csv(output_dir / "per_image_metrics.csv", per_image)
    write_csv(output_dir / "curve_points.csv", curve_rows)
    write_tables(summary, len(per_image), output_dir)
    from curve_plots import save_mean_curves, save_per_image_curves, save_pointing_game

    page_size = int(own.get("figure_page_size", 25))
    save_mean_curves(curves, summary, plots_dir / "deletion_insertion_curves_mean")
    metrics_by_id = {row["image_id"]: row for row in per_image}
    crops_by_id = {row["image_id"]: [float(v) for v in summaries[row["image_id"]]["crop_box_original"].split(";")] for row in per_image}
    ids = [row["image_id"] for row in per_image]
    path_by_id = {item["image_id"]: item["path"] for item in images}
    pages = math.ceil(len(ids) / page_size)
    limits = None
    for page in range(pages):
        chunk = ids[page * page_size:(page + 1) * page_size]
        label = f"page {page + 1}/{pages} (images {page * page_size + 1}-{page * page_size + len(chunk)})"
        limits = save_per_image_curves({i: curves[i] for i in chunk}, metrics_by_id,
                                       plots_dir / "per_image_curves" / f"deletion_insertion_curves_page_{page + 1:02d}",
                                       page_label=label, y_limits=limits, all_curves=curves)
        save_pointing_game({i: path_by_id[i] for i in chunk},
                           {i: crops_by_id[i] for i in chunk}, {i: crop_boxes[i] for i in chunk}, {i: points[i] for i in chunk},
                           {i: metrics_by_id[i] for i in chunk}, tolerance_px,
                           plots_dir / "pointing_game" / f"pointing_game_page_{page + 1:02d}", page_label=label, totals=summary)
    log(f"Deletion AUC {summary['deletion_auc']:.4f} | Insertion AUC {summary['insertion_auc']:.4f} | AOPC {summary['aopc']:.4f} | "
        f"Pointing {summary['pointing_game']:.4f} ({summary['pointing_game_hits']}/{summary['pointing_game_images']}) | "
        f"strict {summary['pointing_game_no_tolerance']:.4f} ({summary['pointing_game_hits_no_tolerance']}/{summary['pointing_game_images']})")
    log(f"all {len(checks)} checks passed; outputs written to {output_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
