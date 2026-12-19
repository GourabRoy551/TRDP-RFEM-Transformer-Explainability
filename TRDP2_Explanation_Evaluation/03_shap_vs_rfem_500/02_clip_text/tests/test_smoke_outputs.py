"""The saved CLIP Text smoke outputs satisfy the Prompt 05 gates."""

import math

from conftest import EXP, SMOKE
from p01_paths import read_json

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def test_smoke_checks_passed():
    checks = read_json(SMOKE / "smoke_checks.json")
    assert checks["all_checks_passed"] is True and checks["failures"] == {}
    assert checks["shap_parity"]["max_abs_score_diff"] <= checks["parity_tolerance"] == 1e-5
    assert checks["shap_parity"]["prediction_mismatches"] == [] and checks["shap_parity"]["unit_mismatches"] == []
    assert checks["scorer_parity"]["prompt_source_verification_passed"] is True
    assert checks["regression"]["fixture_exact"] == {"S1": True, "S2": True, "S4": True}
    assert all(v is True for v in checks["rerun_and_resume"].values() if isinstance(v, bool))


def test_records_complete_finite_and_flagged():
    for folder, ids in (("evaluation", read_json(EXP / "config" / "smoke_set.json")["ids"]),
                        ("regression_S1_S10", [f"S{i}" for i in range(1, 11)])):
        progress = read_json(SMOKE / folder / "progress.json")
        assert progress["status"] == "complete" and progress["complete"] == len(ids)
        assert not list((SMOKE / folder / "failures").glob("*.json"))
        for sid in ids:
            rec = read_json(SMOKE / folder / "records" / f"{sid}.json")
            for key in K_KEYS:
                e = rec["rfem"]["variants"]["literal_trdp1"]["per_k"][key]
                assert all(math.isfinite(x) for x in e["token_scores"] + e["word_scores"])
                content = [s for s, c in zip(e["word_scores"], rec["units"]["is_content"]) if c]
                assert e["is_empty"] == all(s == 0 for s in content)
                assert 0.0 <= e["bos_sink_mass_fraction"] <= 1.0


def test_bos_sink_diagnostics_recorded():
    """The BOS sink documented in TRDP1 context.md section 16 is measured, not hidden."""
    checks = read_json(SMOKE / "smoke_checks.json")
    for s in checks["per_sentence"]:
        assert s["head_weights"] == [1.0]
        assert s["prefilter_eos_row_bos_mass_mean"] > 0.9
        assert set(s["empty_by_k"]) == set(K_KEYS)


def test_regression_set_kept_separate():
    eval_ids = {p.stem for p in (SMOKE / "evaluation" / "records").glob("*.json")}
    reg_ids = {p.stem for p in (SMOKE / "regression_S1_S10" / "records").glob("*.json")}
    assert reg_ids == {f"S{i}" for i in range(1, 11)} and not eval_ids & reg_ids
