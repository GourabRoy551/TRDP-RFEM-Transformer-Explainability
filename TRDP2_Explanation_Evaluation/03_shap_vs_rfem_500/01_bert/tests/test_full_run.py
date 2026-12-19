"""Prompt 04 gates on the saved full-run outputs (generation, metrics, audit, reproducibility, plots)."""

import csv
import math

import pytest

from conftest import EXP
from p01_paths import read_json

FULL = EXP / "outputs" / "values" / "full"
METRICS = EXP / "outputs" / "metrics"
PLOTS = EXP / "outputs" / "plots"
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
HEADLINE = ["comprehensiveness", "sufficiency", "deletion_aopc", "rationale_precision", "rationale_recall", "rationale_f1"]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_generation_complete_in_order(settings):
    progress = read_json(FULL / "progress.json")
    assert progress["status"] == "complete" and progress["complete"] == 500 and progress["failures"] == []
    assert not list((FULL / "failures").glob("*.json"))
    ids = [r["sentence_id"] for r in rows(EXP / "data" / "evaluation_500.csv")]
    sentence = rows(FULL / "sentence_level.csv")
    assert len(sentence) == 500 * 2 * 4
    assert [r["sentence_id"] for r in sentence[::8]] == ids
    for sid in (ids[0], ids[250], ids[-1]):
        rec = read_json(FULL / "records" / f"{sid}.json")
        assert rec["settings_signature"] == settings["signature"]
        for variant in ("literal_trdp1", "bert_value_preserving"):
            assert sorted(rec["rfem"]["variants"][variant]["per_k"]) == K_KEYS


def test_metric_gate_and_harness():
    checks = read_json(METRICS / "metric_checks.json")
    assert checks["gate_passed"] is True and all(checks["checks"].values())
    assert checks["checks"]["harness_reproduces_shap_metrics"] is True
    assert checks["checks"]["source_shap_experiment_unchanged"] is True
    assert checks["checks"]["shap_metrics_folder_unchanged"] is True
    assert checks["rationale"]["evaluated_sentences"] == 468
    assert checks["fractions"] == [0.1, 0.2, 0.3, 0.5]
    assert abs(checks["model_scale_mean_abs_decision_score"] - 6.059069526590407) < 1e-12


def test_per_sentence_metrics_complete_and_finite():
    data = rows(METRICS / "per_sentence_metrics.csv")
    assert len(data) == 4000
    for r in data:
        for col in ("comprehensiveness", "sufficiency", "deletion_aopc"):
            assert math.isfinite(float(r[col]))
        if r["rationale_evaluated"] == "1":
            assert all(math.isfinite(float(r[c])) for c in HEADLINE[3:])
        else:
            assert all(r[c] == "NA" for c in HEADLINE[3:])
        for f in ("f10", "f20", "f30", "f50"):
            assert f"comprehensiveness_{f}" in r and f"rationale_f1_{f}" in r
    assert sum(r["rationale_evaluated"] == "1" for r in data) == 468 * 8


def test_empty_maps_stay_flagged():
    data = rows(METRICS / "per_sentence_metrics.csv")
    for r in data:
        assert r["ranking_is_meaningful"] == str(1 - int(r["is_empty"]))
        if r["is_empty"] == "1":
            assert r["n_nonzero_content_words"] == "0" and float(r["zero_score_selected_fraction"]) == 1.0


def test_independent_audit_and_reproducibility():
    audit = read_json(METRICS / "audit_recompute.json")
    assert audit["all_checks_passed"] is True and audit["failures"] == []
    repro = read_json(METRICS / "reproducibility.json")
    assert repro["all_checks_passed"] is True
    assert repro["records_differing_excluding_runtime"] == []
    assert all(repro["metric_files_byte_identical"].values())


def test_summary_tables_direction_and_no_best_k():
    for stem in ("summary_table", "sensitivity_summary_table"):
        md = (METRICS / f"{stem}.md").read_text(encoding="utf-8")
        assert "Sufficiency ↓" in md and "Comprehensiveness ↑" in md and "Deletion AOPC ↑" in md
        assert "best" not in md.lower().replace("no best k is selected", "")
        tex = (METRICS / f"{stem}.tex").read_text(encoding="utf-8")
        assert "$\\downarrow$" in tex and "$\\uparrow$" in tex
    summary = rows(METRICS / "summary_by_k.csv")
    assert len(summary) == 8 and {r["k"] for r in summary} == {"0.0", "0.3", "0.5", "1.0"}
    for r in summary:
        assert r["failures"] == "0" and r["sentences"] == "500" and r["rationale_sentences"] == "468"


@pytest.mark.parametrize("stem", ["fig1_metric_by_k", "fig2_comprehensiveness_sufficiency_distributions",
                                  "fig3_deletion_aopc", "fig4_rationale_by_k", "fig5_empty_map_and_retained_words"])
def test_summary_plots_png_and_pdf(stem):
    for ext in ("png", "pdf"):
        assert (PLOTS / f"{stem}.{ext}").stat().st_size > 10_000


def test_token_bar_plots():
    reps = read_json(EXP / "config" / "representative_sentences.json")["ids"]
    assert len(reps) >= 10
    for sid in reps:
        assert (PLOTS / "token_bars" / f"token_bars_representative_{sid}.png").exists()
    for i in range(1, 11):
        assert (PLOTS / "token_bars" / f"token_bars_S1_S10_S{i}.png").exists()
    assert (PLOTS / "token_bars_S1_S10.pdf").exists() and (PLOTS / "token_bars_representative.pdf").exists()
    assert len(list(PLOTS.rglob("*.pdf"))) == 7  # 5 summary figures + 2 multi-page token-bar books
