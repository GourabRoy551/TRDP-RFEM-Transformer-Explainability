"""New core vs TRDP1 golden fixtures at every intermediate stage (given identical input attentions)."""

from pathlib import Path

import numpy as np
import pytest

from conftest import FIXTURE_IDS, FIXTURES
from core_validation import ATOL, FIXTURE_DIR, K_VALUES, RTOL, compare_fixture
from p01_paths import ROOT, SNAPSHOT_DIR, read_json, sha256_file

STAGES = ["layer_norms", "head_rollouts", "standard_rollout", "weights"] + [
    f"K{k}_{s}" for k in K_VALUES
    for s in ("means", "stds", "thresholds", "filtered", "survival_pattern", "aggregated", "readout")
]


@pytest.fixture(scope="module")
def comparisons():
    return {fid: compare_fixture(meta, arrays) for fid, (meta, arrays) in zip(FIXTURE_IDS, FIXTURES)}


def test_fixture_coverage():
    by_adapter = {}
    for meta, _ in FIXTURES:
        by_adapter.setdefault(meta["adapter"], []).append(meta)
    assert {m["sample_id"] for m in by_adapter["bert"]} >= {"S1", "S2"}
    assert {m["sample_id"] for m in by_adapter["clip_text"]} >= {"S1", "S2"}
    assert any(m["label"] == "NEG" for m in by_adapter["bert"])
    assert len(by_adapter["clip_vision"]) >= 2


def test_fixture_provenance():
    provenance = read_json(FIXTURE_DIR / "provenance.json")
    manifest = read_json(ROOT / "SOURCE_MANIFEST.json")
    frozen = {Path(e["path"]).name: e["sha256"] for e in manifest["rfem_sources"]["authoritative_scripts"].values()}
    assert provenance["trdp1_snapshot_sha256"] == frozen
    for name, digest in frozen.items():
        assert sha256_file(SNAPSHOT_DIR / name) == digest
    assert provenance["k_values"] == K_VALUES
    for sample in provenance["samples"]:
        assert sha256_file(FIXTURE_DIR / sample["file"]) == sample["sha256"], sample["file"]


@pytest.mark.parametrize("fid", FIXTURE_IDS)
@pytest.mark.parametrize("stage", STAGES)
def test_stage_matches_trdp1(comparisons, fid, stage):
    entry = comparisons[fid]["stages"][stage]
    assert entry["shape_match"], entry
    assert entry["within_tolerance"], f"{fid} {stage}: max |diff| {entry['max_abs_diff']} (atol={ATOL}, rtol={RTOL})"
    if stage.endswith("survival_pattern"):
        assert entry["exact"], f"{fid}: survival pattern differs from TRDP1"


@pytest.mark.parametrize("fid", [f for f in FIXTURE_IDS if not f.startswith("clip_vision")])
def test_trdp1_display_values(comparisons, fid):
    for k in K_VALUES:
        assert comparisons[fid]["stages"][f"K{k}_display_values"]["within_tolerance"]


@pytest.mark.parametrize("fid", [f for f in FIXTURE_IDS if f.startswith("clip_vision")])
def test_vision_patch_grid(comparisons, fid):
    for k in K_VALUES:
        assert comparisons[fid]["stages"][f"K{k}_patch_grid"]["within_tolerance"]


def test_cpu_core_is_bit_identical_to_trdp1(comparisons):
    """Stronger than the float32 tolerance: on CPU the core reproduces TRDP1 exactly."""
    inexact = {fid: [s for s, e in c["stages"].items() if not e["exact"]] for fid, c in comparisons.items()}
    assert not any(inexact.values()), inexact


def test_fixture_arrays_finite(fixtures):
    for meta, arrays in fixtures:
        for key, value in arrays.items():
            if np.issubdtype(value.dtype, np.floating):
                assert np.isfinite(value).all(), (meta["file"], key)
