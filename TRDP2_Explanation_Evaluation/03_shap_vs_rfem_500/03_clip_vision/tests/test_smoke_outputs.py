"""Saved CLIP Vision smoke outputs satisfy the Prompt 07 gates."""

import math

from conftest import EXP, SMOKE
from p01_paths import read_json

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def test_smoke_checks_passed():
    checks = read_json(SMOKE / "smoke_checks.json")
    assert checks["all_checks_passed"] is True and checks["failures"] == {}
    assert checks["token_order"]["passed"] and checks["marker_mapping"]["passed"]
    assert checks["shap_input_parity"]["max_abs_embedding_diff"] == 0.0
    assert checks["trdp1"]["fixture_exact"] == {"I1": True, "I2": True}
    assert all(r["patch_survival_pattern_identical_all_k"] for r in checks["trdp1"]["smoke_trdp1_path"])
    assert all(v is True for v in checks["rerun_and_resume"].values() if isinstance(v, bool))
    assert checks["record_checks"]["max_crop_box_diff_vs_shap"] <= 0.005


def test_smoke_set_coverage():
    sel = read_json(EXP / "config" / "smoke_set.json")
    assert len(sel["ids"]) >= 5 and sel["ids"][:2] == ["COCO_000000177489", "COCO_000000139260"]
    ratios = [p["aspect_ratio"] for p in sel["picks"]]
    assert min(ratios) < 0.7 and max(ratios) > 2.0 and any(abs(r - 1) < 0.01 for r in ratios)
    assert {"smallest_target", "off_centre_target"} <= {p["criterion"] for p in sel["picks"]}


def test_records_and_progress():
    progress = read_json(SMOKE / "progress.json")
    ids = read_json(EXP / "config" / "smoke_set.json")["ids"]
    assert progress["status"] == "complete" and progress["complete"] == len(ids) and not progress["failures"]
    for iid in ids:
        rec = read_json(SMOKE / "records" / f"{iid}.json")
        for key in K_KEYS:
            e = rec["rfem"]["variants"]["literal_trdp1"]["per_k"][key]
            assert len(e["patch_values"]) == 49 and all(math.isfinite(v) for v in e["patch_values"])


def test_visual_inspection_sheets_exist():
    ids = read_json(EXP / "config" / "smoke_set.json")["ids"]
    folder = EXP / "outputs" / "plots" / "smoke"
    assert (folder / "smoke_overlays.pdf").stat().st_size > 50_000
    for iid in ids:
        assert (folder / f"{iid}.png").stat().st_size > 50_000
