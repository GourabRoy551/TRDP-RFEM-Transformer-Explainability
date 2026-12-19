"""The port reproduces the 10-image reference results from its stored (read-only) outputs.

The reference experiment is the methodology oracle: re-deriving its rankings, AUCs, AOPC,
dataset means, patch-centre coordinates, pointing hits and Table 3 of main.pdf with the
ported code shows the metric definitions are unchanged. No model is run.
"""

from __future__ import annotations

import numpy as np
import pytest

from pointing_geometry import patch_centre
from vision_metrics import aopc, clip_box, curve_auc, fraction_count, pointing_hit, rank_patches

FRACTIONS = [0.1, 0.2, 0.3, 0.5]


def by_image(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["image_id"], []).append(row)
    return grouped


def test_ranking_reproduces_reference_curve_order(reference):
    points = by_image(reference["curve_points"])
    with np.load(reference["npz"]) as arrays:
        for row in reference["per_image"]:
            grid = arrays[f"{row['image_id']}_patch_shap"]
            expected = [int(p["patch_changed_at_step"]) for p in points[row["image_id"]][1:]]
            assert rank_patches(grid) == expected
            assert rank_patches(grid)[0] == int(row["max_shap_patch_index"])


def test_auc_and_aopc_reproduce_reference_values(reference):
    points = by_image(reference["curve_points"])
    for row in reference["per_image"]:
        deletion = np.array([float(p["deletion_score"]) for p in points[row["image_id"]]])
        insertion = np.array([float(p["insertion_score"]) for p in points[row["image_id"]]])
        assert curve_auc(deletion) == pytest.approx(float(row["deletion_auc"]), abs=1e-12)
        assert curve_auc(insertion) == pytest.approx(float(row["insertion_auc"]), abs=1e-12)
        value, drops = aopc(float(row["original_score"]), deletion, FRACTIONS)
        assert value == pytest.approx(float(row["aopc"]), abs=1e-12)
        assert [fraction_count(f, 49) for f in FRACTIONS] == [int(row[f"patches_removed_f{int(f * 100):02d}"]) for f in FRACTIONS]


def test_unweighted_means_reproduce_reference_table(reference):
    rows = reference["per_image"]
    for metric, column in (("Deletion AUC ↓", "deletion_auc"), ("Insertion AUC ↑", "insertion_auc"), ("AOPC ↑", "aopc")):
        assert float(np.mean([float(r[column]) for r in rows])) == pytest.approx(float(reference["summary"][metric]), abs=1e-12)
    assert np.mean([int(r["pointing_game_hit"]) for r in rows]) == pytest.approx(float(reference["summary"]["Pointing/Localization Accuracy ↑"]))


def test_patch_centre_reproduces_reference_coordinates_exactly(reference):
    for row in reference["per_image"]:
        crop = [float(v) for v in reference["image_summary"][row["image_id"]]["crop_box_original"].split(";")]
        (r, c), centre, point = patch_centre(int(row["max_shap_patch_index"]), (7, 7), 32, crop)
        assert (r, c) == (int(row["max_shap_patch_row"]), int(row["max_shap_patch_col"]))
        assert centre == (float(row["max_shap_centre_x_model_input"]), float(row["max_shap_centre_y_model_input"]))
        assert point == (float(row["max_shap_centre_x_original_image"]), float(row["max_shap_centre_y_original_image"]))


def test_pointing_hits_reproduce_reference_and_table3(reference):
    hits, strict = 0, 0
    for row in reference["per_image"]:
        crop = [float(v) for v in reference["image_summary"][row["image_id"]]["crop_box_original"].split(";")]
        boxes = [tuple(float(b[k]) for k in ("x0", "y0", "x1", "y1")) for b in reference["boxes"]
                 if b["image_id"] == row["image_id"] and b["status"] == "approved"]
        visible = [b for b in (clip_box(box, crop) for box in boxes) if b is not None]
        point = (float(row["max_shap_centre_x_original_image"]), float(row["max_shap_centre_y_original_image"]))
        assert int(pointing_hit(point, visible, 15.0)) == int(row["pointing_game_hit"])
        assert int(pointing_hit(point, visible, 0.0)) == int(row["pointing_game_hit_no_tolerance"])
        hits += pointing_hit(point, visible, 15.0)
        strict += pointing_hit(point, visible, 0.0)
    assert (hits, strict) == (9, 7)            # main.pdf Table 3: 0.9000 (9/10) and strict 0.7000 (7/10)


def test_reference_faithfulness_selection_crosscheck_applies(reference):
    """All reference patch values are >= 0, so the |SHAP| and signed selections coincide (the guard is a no-op there)."""
    from run_vision_metrics import faithfulness_selection_applies

    stored = {(r["image_id"], float(r["fraction"])): [int(v) for v in r["selected_patches"].split()] for r in reference["faithfulness"]}
    with np.load(reference["npz"]) as arrays:
        for row in reference["per_image"]:
            grid = np.asarray(arrays[f"{row['image_id']}_patch_shap"], dtype=np.float64)
            order = rank_patches(grid)
            for f in FRACTIONS:
                k = fraction_count(f, 49)
                assert faithfulness_selection_applies(order, grid, k)
                assert order[:k] == stored[(row["image_id"], f)]


def test_five_row_table_from_reference_summary_matches_table3(reference, tmp_path):
    from run_vision_metrics import TABLE_ROWS, write_tables

    summary = dict(reference["checks"]["summary"])
    summary["pointing_game_hits_no_tolerance"] = 7
    write_tables(summary, 10, tmp_path)
    import csv

    with (tmp_path / "summary_table.csv").open(encoding="utf-8") as stream:
        table = {row["Metric"]: float(row["CLIP Vision"]) for row in csv.DictReader(stream)}
    assert list(table) == list(TABLE_ROWS)
    expected = [0.7109, 0.8492, 0.1995, 0.9000, 0.7000]                    # main.pdf Table 3
    assert [round(table[name], 4) for name in TABLE_ROWS] == expected
