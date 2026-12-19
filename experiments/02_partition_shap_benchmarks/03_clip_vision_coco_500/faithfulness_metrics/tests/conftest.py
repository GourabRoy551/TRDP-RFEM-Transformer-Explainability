"""Shared fixtures: the saved outputs of run_vision_metrics.py and the read-only reference outputs."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

try:  # rfem: shap must be imported before torch (pyarrow DLL issue)
    import shap  # noqa: F401
except ImportError:
    pass

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from source_link import OUTPUT_DIR  # noqa: E402

REFERENCE_METRICS = ROOT.parents[1] / "clip_vision_shap_faithfulness_metrics"
REFERENCE_SHAP = ROOT.parents[1] / "clip_vision_shap"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _output(name: str) -> Path:
    path = OUTPUT_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not written yet (run src/run_vision_metrics.py after the SHAP run)")
    return path


@pytest.fixture(scope="session")
def checks():
    return json.loads(_output("checks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def per_image():
    return read_csv(_output("per_image_metrics.csv"))


@pytest.fixture(scope="session")
def curve_points():
    return read_csv(_output("curve_points.csv"))


@pytest.fixture(scope="session")
def summary_table():
    return {row["Metric"]: row["CLIP Vision"] for row in read_csv(_output("summary_table.csv"))}


@pytest.fixture(scope="session")
def reference():
    """Read-only outputs of the 10-image reference experiment (the methodology oracle)."""
    needed = [REFERENCE_METRICS / "outputs" / "per_image_metrics.csv", REFERENCE_SHAP / "outputs" / "values" / "clip_vision_i1_i10" / "shap_arrays.npz"]
    if not all(p.exists() for p in needed):
        pytest.skip("reference experiment outputs not found")
    return {
        "per_image": read_csv(REFERENCE_METRICS / "outputs" / "per_image_metrics.csv"),
        "curve_points": read_csv(REFERENCE_METRICS / "outputs" / "curve_points.csv"),
        "summary": {row["Metric"]: row["CLIP Vision"] for row in read_csv(REFERENCE_METRICS / "outputs" / "summary_table.csv")},
        "checks": json.loads((REFERENCE_METRICS / "outputs" / "checks.json").read_text(encoding="utf-8")),
        "boxes": read_csv(REFERENCE_METRICS / "annotations" / "pointing_game_boxes.csv"),
        "image_summary": {r["image_id"]: r for r in read_csv(REFERENCE_SHAP / "outputs" / "values" / "clip_vision_i1_i10" / "image_summary.csv")},
        "faithfulness": read_csv(REFERENCE_SHAP / "outputs" / "evaluation" / "clip_vision_i1_i10" / "faithfulness.csv"),
        "npz": REFERENCE_SHAP / "outputs" / "values" / "clip_vision_i1_i10" / "shap_arrays.npz",
    }
