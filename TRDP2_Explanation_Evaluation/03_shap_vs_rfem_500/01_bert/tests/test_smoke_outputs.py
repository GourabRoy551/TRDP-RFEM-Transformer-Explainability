"""The saved smoke outputs satisfy the Prompt 03 gates (smoke_check.py results plus direct re-checks)."""

import math

from conftest import EXP, SMOKE
from p01_paths import read_json, sha256_file

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def test_smoke_checks_passed():
    checks = read_json(SMOKE / "smoke_checks.json")
    assert checks["all_checks_passed"] is True and checks["failures"] == {}
    assert checks["shap_parity"]["max_abs_logit_diff"] <= checks["parity_tolerance"] == 2e-5
    assert checks["regression"]["fixture_exact"] == {"S1": True, "S2": True, "S4": True}
    assert all(v is True for k, v in checks["rerun_and_resume"].items() if isinstance(v, bool))


def test_smoke_set_coverage():
    selection = read_json(EXP / "config" / "smoke_set.json")
    picks = selection["picks"]
    assert len(selection["ids"]) >= 5 and selection["labels_covered"] == ["NEG", "POS"]
    assert min(p["n_content"] for p in picks) <= 3 and max(p["n_content"] for p in picks) >= 30
    assert any(p["n_multi_piece"] > 0 for p in picks) and any(p["n_punct"] >= 2 for p in picks)
    assert any("but" in p["contrast_markers"] for p in picks)
    assert selection["source_sha256"] == sha256_file(EXP / "data" / "evaluation_500.csv")


def test_records_complete_and_finite():
    for folder, expected in (("evaluation", read_json(EXP / "config" / "smoke_set.json")["ids"]),
                             ("regression_S1_S10", [f"S{i}" for i in range(1, 11)])):
        progress = read_json(SMOKE / folder / "progress.json")
        assert progress["status"] == "complete" and progress["complete"] == len(expected)
        assert not list((SMOKE / folder / "failures").glob("*.json"))
        for sid in expected:
            rec = read_json(SMOKE / folder / "records" / f"{sid}.json")
            for variant in ("literal_trdp1", "bert_value_preserving"):
                for key in K_KEYS:
                    e = rec["rfem"]["variants"][variant]["per_k"][key]
                    assert all(math.isfinite(x) for x in e["token_scores"] + e["word_scores"])
                    content = [s for s, c in zip(e["word_scores"], rec["units"]["is_content"]) if c]
                    assert e["is_empty"] == all(s == 0 for s in content)


def test_regression_set_kept_separate():
    eval_ids = {p.stem for p in (SMOKE / "evaluation" / "records").glob("*.json")}
    reg_ids = {p.stem for p in (SMOKE / "regression_S1_S10" / "records").glob("*.json")}
    assert reg_ids == {f"S{i}" for i in range(1, 11)} and not eval_ids & reg_ids
    assert all(i.startswith("EV") for i in eval_ids)


def test_empty_and_tie_cases_present_and_flagged():
    """The smoke set exercises both diagnostics: at least one empty map and one tie among non-zero words."""
    checks = read_json(SMOKE / "smoke_checks.json")
    empties = [s for s in checks["per_sentence"] if any(s["empty_by_k"].values())]
    ties = [s for s in checks["per_sentence"] if any(v > 0 for v in s["nonzero_tied_units_by_k"].values())]
    assert empties and ties
