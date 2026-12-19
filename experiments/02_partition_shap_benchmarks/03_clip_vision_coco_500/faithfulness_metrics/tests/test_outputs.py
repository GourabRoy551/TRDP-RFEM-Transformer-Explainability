"""Completeness and internal consistency of the saved outputs (skipped until run_vision_metrics.py has run)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from source_link import OUTPUT_DIR, ROOT, SOURCE_ROOT, load_own_config
from vision_metrics import curve_auc

FIVE_ROWS = ["Deletion AUC ↓", "Insertion AUC ↑", "AOPC ↑", "Pointing/Localization Accuracy, 15 px ↑", "Pointing Accuracy, strict 0 px ↑"]


def image_ids() -> list[str]:
    with (SOURCE_ROOT / "data" / "images.csv").open(encoding="utf-8") as stream:
        return [row["image_id"] for row in csv.DictReader(stream)]


def test_all_gates_passed(checks):
    assert checks["gate_passed"] is True
    assert all(checks["checks"].values())
    for name in ("source_experiment_unchanged", "image_folder_unchanged", "model_parameters_unchanged", "model_in_eval_mode",
                 "pointing_boxes_csv_matches_frozen_sha256", "pointing_boxes_no_image_excluded", "source_run_gates_passed"):
        assert checks["checks"][name], name
    assert checks["pointing_game"]["available"] is False
    assert checks["pointing_game"]["author_boxes"]["all_rows_reviewed"] is True


def test_all_images_with_fifty_curve_points_each(per_image, curve_points):
    ids = image_ids()
    assert len(ids) == load_own_config()["expected_image_count"]
    assert [row["image_id"] for row in per_image] == ids
    steps: dict[str, list[int]] = {}
    for row in curve_points:
        steps.setdefault(row["image_id"], []).append(int(row["step"]))
    assert list(steps) == ids
    assert all(value == list(range(50)) for value in steps.values())


def test_aucs_recompute_from_curve_points(per_image, curve_points):
    by_image: dict[str, list[dict[str, str]]] = {}
    for p in curve_points:
        by_image.setdefault(p["image_id"], []).append(p)
    for row in per_image:
        points = by_image[row["image_id"]]
        deletion = [float(p["deletion_score"]) for p in points]
        insertion = [float(p["insertion_score"]) for p in points]
        assert float(row["deletion_auc"]) == pytest.approx(curve_auc(deletion), abs=1e-12)
        assert float(row["insertion_auc"]) == pytest.approx(curve_auc(insertion), abs=1e-12)
        drops = [float(row["original_score"]) - deletion[int(row[f"patches_removed_{label}"])] for label in ("f10", "f20", "f30", "f50")]
        assert float(row["aopc"]) == pytest.approx(np.mean(drops), abs=1e-12)
        assert [int(row[f"patches_removed_{label}"]) for label in ("f10", "f20", "f30", "f50")] == [5, 10, 15, 25]


def test_curves_run_between_original_and_fully_blurred(per_image, curve_points):
    by_image: dict[str, list[dict[str, str]]] = {}
    for p in curve_points:
        by_image.setdefault(p["image_id"], []).append(p)
    for row in per_image:
        points = by_image[row["image_id"]]
        original, blurred = float(row["original_score"]), float(row["fully_blurred_score"])
        assert float(points[0]["deletion_score"]) == pytest.approx(original, abs=1e-5)
        assert float(points[-1]["deletion_score"]) == pytest.approx(blurred, abs=1e-5)
        assert float(points[0]["insertion_score"]) == pytest.approx(blurred, abs=1e-5)
        assert float(points[-1]["insertion_score"]) == pytest.approx(original, abs=1e-5)
        changed = [int(p["patch_changed_at_step"]) for p in points[1:]]
        assert sorted(changed) == list(range(49))
        abs_values = [float(p["patch_abs_shap"]) for p in points[1:]]
        assert abs_values == sorted(abs_values, reverse=True)


def test_summary_table_has_five_rows_and_is_mean_of_per_image(per_image, summary_table):
    assert list(summary_table) == FIVE_ROWS
    for metric, column in (("Deletion AUC ↓", "deletion_auc"), ("Insertion AUC ↑", "insertion_auc"), ("AOPC ↑", "aopc")):
        assert float(summary_table[metric]) == pytest.approx(np.mean([float(row[column]) for row in per_image]), abs=1e-12)
    pointed = [row for row in per_image if row["pointing_game_hit"] != "NA"]
    assert float(summary_table[FIVE_ROWS[3]]) == pytest.approx(np.mean([int(r["pointing_game_hit"]) for r in pointed]), abs=1e-12)
    assert float(summary_table[FIVE_ROWS[4]]) == pytest.approx(np.mean([int(r["pointing_game_hit_no_tolerance"]) for r in pointed]), abs=1e-12)
    for suffix in (".md", ".tex"):
        text = (OUTPUT_DIR / f"summary_table{suffix}").read_text(encoding="utf-8")
        assert "strict" in text


def test_pointing_game_recomputes_from_approved_boxes(per_image, checks):
    from pointing_geometry import patch_centre
    from vision_metrics import clip_box, pointing_hit

    with (ROOT / "annotations" / "pointing_game_boxes.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["status"] for row in rows} == {"approved"}
    with (SOURCE_ROOT / "outputs" / "values" / load_own_config()["source_run_name"] / "image_summary.csv").open(encoding="utf-8") as stream:
        crops = {row["image_id"]: [float(v) for v in row["crop_box_original"].split(";")] for row in csv.DictReader(stream)}
    tolerance = float(checks["summary"]["pointing_game_tolerance_px"])
    assert tolerance == 15.0 and checks["summary"]["pointing_game_strict_tolerance_px"] == 0.0
    for row in per_image:
        boxes = [tuple(float(box[k]) for k in ("x0", "y0", "x1", "y1")) for box in rows if box["image_id"] == row["image_id"]]
        visible = [b for b in (clip_box(box, crops[row["image_id"]]) for box in boxes) if b is not None]
        _, _, point = patch_centre(int(row["max_shap_patch_index"]), (7, 7), 32, crops[row["image_id"]])
        assert point == (float(row["max_shap_centre_x_original_image"]), float(row["max_shap_centre_y_original_image"]))
        assert int(row["pointing_game_hit"]) == int(pointing_hit(point, visible, tolerance))
        assert int(row["pointing_game_hit_no_tolerance"]) == int(pointing_hit(point, visible, 0.0))
        if int(row["pointing_game_hit_no_tolerance"]):
            assert int(row["pointing_game_hit"]) == 1


def test_figures_exist_and_are_paginated(per_image):
    pages = -(-len(per_image) // load_own_config()["figure_page_size"])
    for suffix in (".png", ".pdf"):
        assert (OUTPUT_DIR / "plots" / f"deletion_insertion_curves_mean{suffix}").stat().st_size > 10_000
        for page in range(1, pages + 1):
            assert (OUTPUT_DIR / "plots" / "per_image_curves" / f"deletion_insertion_curves_page_{page:02d}{suffix}").exists()
            assert (OUTPUT_DIR / "plots" / "pointing_game" / f"pointing_game_page_{page:02d}{suffix}").exists()
