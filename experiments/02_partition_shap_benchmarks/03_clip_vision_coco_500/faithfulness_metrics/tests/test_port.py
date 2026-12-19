"""Port checks for the 500-image metrics project (no model, no SHAP run needed)."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import REFERENCE_METRICS
from source_link import ROOT, SOURCE_ROOT, SOURCE_SRC, load_own_config

FIVE_ROWS = ["Deletion AUC ↓", "Insertion AUC ↑", "AOPC ↑", "Pointing/Localization Accuracy, 15 px ↑", "Pointing Accuracy, strict 0 px ↑"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ fidelity to the reference

@pytest.mark.parametrize("relative", ["src/vision_metrics.py", "src/source_link.py", "tests/test_vision_metrics.py"])
def test_files_byte_identical_to_reference(relative):
    if not (REFERENCE_METRICS / relative).exists():
        pytest.skip("reference metrics project not found")
    assert sha256(ROOT / relative) == sha256(REFERENCE_METRICS / relative)


def test_locked_metric_settings_equal_reference():
    mine = load_own_config()
    ref = json.loads((REFERENCE_METRICS / "config.json").read_text(encoding="utf-8"))
    for key in ("target_score", "ranking", "masking", "curve_steps", "aopc_fractions", "rescore_tolerance"):
        assert mine[key] == ref[key], key
    for key in ("tolerance_px", "boxes_clipped_to_clip_crop", "point", "annotation_keywords", "annotation_extensions", "boxes_path"):
        assert mine["pointing_game"][key] == ref["pointing_game"][key], key
    assert mine["rescore_tolerance"] == 1e-5 and mine["pointing_game"]["tolerance_px"] == 15
    assert mine["pointing_game"]["strict_tolerance_px"] == 0


def test_source_link_points_to_the_500_image_shap_project():
    assert SOURCE_ROOT == (ROOT.parent / "clip_vision_shap_500").resolve()
    assert (SOURCE_SRC / "evaluate_faithfulness.py").exists()
    assert load_own_config()["source_run_name"] == "clip_vision_coco_500"


# ------------------------------------------------------------------ five-row output schema

def synthetic_summary() -> dict:
    return {"deletion_auc": 0.71, "insertion_auc": 0.85, "aopc": 0.2, "pointing_game": 0.9, "pointing_game_hits": 450,
            "pointing_game_images": 500, "pointing_game_no_tolerance": 0.7, "pointing_game_hits_no_tolerance": 350,
            "pointing_game_tolerance_px": 15.0, "fully_blurred_min": 0.3, "fully_blurred_max": 0.6, "fully_blurred_mean": 0.45}


def test_summary_table_schema_has_five_rows(tmp_path):
    from run_vision_metrics import TABLE_COLUMN, TABLE_ROWS, write_tables

    assert list(TABLE_ROWS) == FIVE_ROWS and TABLE_COLUMN == "CLIP Vision"
    write_tables(synthetic_summary(), 500, tmp_path)
    with (tmp_path / "summary_table.csv").open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["Metric", "CLIP Vision"]
        rows = list(reader)
    assert [r["Metric"] for r in rows] == FIVE_ROWS
    assert [float(r["CLIP Vision"]) for r in rows] == [0.71, 0.85, 0.2, 0.9, 0.7]
    markdown = (tmp_path / "summary_table.md").read_text(encoding="utf-8")
    table_lines = [line for line in markdown.splitlines() if line.startswith("| ") and not line.startswith("| Metric")]
    assert [line.split(" | ")[0][2:] for line in table_lines] == FIVE_ROWS
    assert "0.9000 (450/500)" in markdown and "0.7000 (350/500)" in markdown
    latex = (tmp_path / "summary_table.tex").read_text(encoding="utf-8")
    assert sum(1 for line in latex.splitlines() if line.endswith("\\\\") and not line.startswith("Metric")) == 5
    assert "strict 0" in latex


# ------------------------------------------------------------------ frozen, approved boxes

def test_frozen_approved_boxes_pass_the_pointing_gates():
    from run_vision_metrics import load_author_boxes

    with (SOURCE_ROOT / "data" / "images.csv").open(encoding="utf-8") as stream:
        ids = [row["image_id"] for row in csv.DictReader(stream)]
    boxes, info = load_author_boxes(load_own_config(), ids)
    assert len(ids) == 500 and len(boxes) == 500
    for flag in ("all_rows_reviewed", "every_image_reviewed", "one_target_per_image", "no_image_excluded", "csv_matches_frozen_sha256"):
        assert info[flag] is True, flag
    assert info["boxes_sha256"] == "a5725be18b5f145ef1afc1c665a182363c89cbb7b636223a318ca65d8dd80067"


def test_tampered_boxes_fail_the_gates(tmp_path):
    from run_vision_metrics import load_author_boxes

    source = ROOT / "annotations" / "pointing_game_boxes.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = sorted({r["image_id"] for r in rows})
    rows[0]["status"] = "draft"
    tampered = tmp_path / "boxes.csv"
    with tampered.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    own = copy.deepcopy(load_own_config())
    own["pointing_game"]["boxes_path"] = str(tampered)
    _, info = load_author_boxes(own, ids)
    assert info["all_rows_reviewed"] is False and info["csv_matches_frozen_sha256"] is False


# ------------------------------------------------------------------ faithfulness cross-check guard

def test_crosscheck_guard_detects_sign_dependent_selections():
    from run_vision_metrics import faithfulness_selection_applies
    from vision_metrics import rank_patches

    grid = np.linspace(0.01, 0.49, 49).reshape(7, 7)
    assert faithfulness_selection_applies(rank_patches(grid), grid, 5)       # all >= 0: identical
    grid.flat[0] = -1.0                                                       # largest |value| is negative
    assert not faithfulness_selection_applies(rank_patches(grid), grid, 5)
    assert faithfulness_selection_applies(rank_patches(np.zeros((7, 7))), np.zeros((7, 7)), 25)


# ------------------------------------------------------------------ pagination never changes values

def test_paginated_figures_do_not_change_values(tmp_path):
    from PIL import Image

    from curve_plots import _y_limits, save_per_image_curves, save_pointing_game

    rng = np.random.default_rng(5)
    curves = {f"COCO_{i:012d}": {"deletion": np.sort(rng.random(50))[::-1], "insertion": np.sort(rng.random(50))} for i in range(7)}
    metrics = {k: {"deletion_auc": 0.5, "insertion_auc": 0.6, "pointing_game_hit": 1, "pointing_game_hit_no_tolerance": 0,
                   "pointing_game_target": "dog"} for k in curves}
    frozen = copy.deepcopy(curves)
    page = dict(list(curves.items())[:3])
    limits = save_per_image_curves(page, metrics, tmp_path / "curves_page_01", page_label="page 1/3", all_curves=curves)
    assert limits == _y_limits(curves)                                        # one shared scale across pages
    image = tmp_path / "img.png"
    Image.fromarray((rng.random((120, 160, 3)) * 255).astype(np.uint8)).save(image)
    ids = list(page)
    save_pointing_game({i: image for i in ids}, {i: [20.0, 0.0, 140.0, 120.0] for i in ids}, {i: [(30.0, 10.0, 90.0, 70.0)] for i in ids},
                       {i: (60.0, 40.0) for i in ids}, {i: metrics[i] for i in ids}, 15.0, tmp_path / "pointing_page_01",
                       page_label="page 1/3", totals={"pointing_game_hits": 7, "pointing_game_images": 7, "pointing_game_hits_no_tolerance": 0})
    for stem in ("curves_page_01", "pointing_page_01"):
        assert (tmp_path / f"{stem}.png").stat().st_size > 5_000 and (tmp_path / f"{stem}.pdf").exists()
    for key in curves:
        for kind in ("deletion", "insertion"):
            np.testing.assert_array_equal(curves[key][kind], frozen[key][kind])
