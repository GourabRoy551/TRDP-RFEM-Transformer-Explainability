"""Prompt 08 gates on the saved CLIP Vision full-run outputs (generation, five metrics, audit, reproducibility, plots)."""

import csv
import math

import pytest

from conftest import EXP
from p01_paths import read_json

FULL = EXP / "outputs" / "values" / "full"
METRICS = EXP / "outputs" / "metrics"
PLOTS = EXP / "outputs" / "plots"
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_generation_complete_in_order(settings):
    progress = read_json(FULL / "progress.json")
    assert progress["status"] == "complete" and progress["complete"] == 500 and progress["failures"] == []
    assert not list((FULL / "failures").glob("*.json"))
    images = rows(FULL / "image_level.csv")
    ids = [r["image_id"] for r in rows(EXP / "data" / "images.csv")]
    assert len(images) == 2000 and [r["image_id"] for r in images[::4]] == ids
    patches = rows(FULL / "patch_level.csv")
    for k in K_KEYS:
        assert sum(r["k"] == k for r in patches) == 24500
    rec = read_json(FULL / "records" / f"{ids[0]}.json")
    assert rec["settings_signature"] == settings["signature"] and rec["sha256_verified_before_inference"]


def test_metric_gate_and_harness():
    checks = read_json(METRICS / "metric_checks.json")
    assert checks["gate_passed"] is True and all(checks["checks"].values())
    assert checks["harness_max_errors"] == {"deletion_auc": 0.0, "insertion_auc": 0.0, "aopc": 0.0, "curves": 0.0,
                                            "pointing": 0}
    assert checks["checks"]["source_shap_folders_unchanged"] and checks["checks"]["every_image_has_visible_target_box"]
    assert checks["boxes"]["csv_matches_frozen_sha256"] and checks["boxes"]["no_image_excluded"]
    assert (checks["blur_kernel"], checks["pointing_tolerance_px"], checks["strict_tolerance_px"]) == (128, 15.0, 0.0)


def test_per_image_metrics_and_curves_complete():
    per = rows(METRICS / "per_image_metrics.csv")
    assert len(per) == 2000
    for r in per:
        for col in ("deletion_auc", "insertion_auc", "aopc", "original_score", "fully_blurred_score"):
            assert math.isfinite(float(r[col]))
        assert r["pointing_hit"] in ("0", "1") and r["pointing_hit_strict"] in ("0", "1")
        assert r["ranking_is_meaningful"] == str(1 - int(r["is_empty"]))
        if r["is_empty"] == "1":
            assert r["top_patch_index"] == "0" and r["top_patch_is_index_fallback"] == "1"
    curves = rows(METRICS / "curve_points.csv")
    assert len(curves) == 2000 * 50


def test_audit_and_reproducibility():
    audit = read_json(METRICS / "audit_recompute.json")
    assert audit["all_checks_passed"] is True and audit["failures"] == []
    repro = read_json(METRICS / "reproducibility.json")
    assert repro["all_checks_passed"] is True and repro["records_differing_excluding_runtime"] == []
    assert all(repro["metric_files_byte_identical"].values()) and repro["patch_level_csv_byte_identical"]


def test_summary_table_directions_and_empty_maps():
    md = (METRICS / "summary_table.md").read_text(encoding="utf-8")
    for needle in ("Deletion AUC ↓", "Insertion AUC ↑", "AOPC ↑", "Pointing accuracy, 15 px ↑",
                   "Pointing accuracy, strict 0 px ↑", "Empty-map rate", "No best K is selected", "index fallback"):
        assert needle in md
    summary = rows(METRICS / "summary_by_k.csv")
    assert len(summary) == 4 and all(r["images"] == "500" and r["failures"] == "0" for r in summary)


@pytest.mark.parametrize("stem", ["fig1_mean_deletion_insertion_curves", "fig2_five_metrics_by_k",
                                  "fig3_aopc_drops_by_fraction", "fig4_pointing_by_k",
                                  "fig5_empty_map_and_retained_patches"])
def test_summary_plots(stem):
    for ext in ("png", "pdf"):
        assert (PLOTS / f"{stem}.{ext}").stat().st_size > 10_000


def test_representative_overlays_cover_success_failure_and_empty():
    reps = read_json(EXP / "config" / "representative_overlays.json")
    assert len(reps["ids"]) >= 10
    per = {(r["image_id"], r["k"]): r for r in rows(METRICS / "per_image_metrics.csv")}
    k0 = [per[(i, "0.0")] for i in reps["ids"]]
    assert any(r["pointing_hit"] == "1" for r in k0) and any(r["pointing_hit"] == "0" for r in k0)
    assert any(r["is_empty"] == "1" for r in k0)
    for iid in reps["ids"]:
        assert (PLOTS / "overlays" / f"{iid}.png").stat().st_size > 50_000
    assert (PLOTS / "representative_overlays.pdf").exists()
