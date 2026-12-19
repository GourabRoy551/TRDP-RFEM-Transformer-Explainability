"""Prompt 06 gates on the saved CLIP Text full-run outputs (generation, metrics, audit, reproducibility, plots)."""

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


def test_generation_complete_in_exact_input_order(settings):
    progress = read_json(FULL / "progress.json")
    assert progress["status"] == "complete" and progress["complete"] == 500 and progress["failures"] == []
    assert not list((FULL / "failures").glob("*.json"))
    ids = [r["sentence_id"] for r in rows(EXP / "data" / "evaluation_500.csv")]
    sentence = rows(FULL / "sentence_level.csv")
    assert len(sentence) == 500 * 4 and [r["sentence_id"] for r in sentence[::4]] == ids
    for sid in (ids[0], ids[250], ids[-1]):
        rec = read_json(FULL / "records" / f"{sid}.json")
        assert rec["settings_signature"] == settings["signature"]
        assert sorted(rec["rfem"]["variants"]["literal_trdp1"]["per_k"]) == K_KEYS
        assert rec["attention"]["upper_triangle_max_abs"] == 0.0


def test_metric_gate_harness_and_near_zero_warning():
    checks = read_json(METRICS / "metric_checks.json")
    assert checks["gate_passed"] is True and all(checks["checks"].values())
    assert checks["checks"]["harness_reproduces_shap_metrics"] is True
    assert checks["checks"]["source_shap_experiment_unchanged"] and checks["checks"]["shap_metrics_folder_unchanged"]
    assert checks["sentences_with_abs_margin_below_1e-3"] == 73
    assert "unstable" in checks["near_zero_margin_warning"]
    assert abs(checks["model_scale_mean_abs_decision_score"] - 0.0046170310378074175) < 1e-15
    assert checks["rationale"]["evaluated_sentences"] == 468


def test_per_sentence_metrics_complete():
    data = rows(METRICS / "per_sentence_metrics.csv")
    assert len(data) == 2000
    for r in data:
        for col in ("comprehensiveness", "sufficiency", "deletion_aopc", "comprehensiveness_raw", "sufficiency_raw"):
            assert math.isfinite(float(r[col]))
        assert ("NA" in (r["rationale_f1"],)) == (r["rationale_evaluated"] == "0")
        for f in ("f10", "f20", "f30", "f50"):
            for prefix in ("comprehensiveness_", "comprehensiveness_raw_", "sufficiency_raw_", "deletion_normalized_drop_"):
                assert f"{prefix}{f}" in r
    assert sum(r["near_zero_margin"] == "1" for r in data) == 73 * 4


def test_empty_maps_flagged_and_positional():
    data = rows(METRICS / "per_sentence_metrics.csv")
    assert all(r["is_empty"] == "1" and r["ranking_is_meaningful"] == "0" and r["ranking_equals_positional"] == "1"
               for r in data)
    summary = rows(METRICS / "summary_by_k.csv")
    assert all(float(s["empty_map_rate"]) == 1.0 and float(s["bos_sink_mass_mean"]) == 1.0 for s in summary)
    for col in ("deletion_aopc_median", "comprehensiveness_median", "sufficiency_median",
                "deletion_aopc_mean_excluding_near_zero_margin"):
        assert all(math.isfinite(float(s[col])) for s in summary)


def test_audit_and_reproducibility():
    audit = read_json(METRICS / "audit_recompute.json")
    assert audit["all_checks_passed"] is True and audit["failures"] == []
    repro = read_json(METRICS / "reproducibility.json")
    assert repro["all_checks_passed"] is True and repro["records_differing_excluding_runtime"] == []
    assert all(repro["metric_files_byte_identical"].values())


def test_tables_state_directions_empty_maps_and_no_best_k():
    md = (METRICS / "summary_table.md").read_text(encoding="utf-8")
    for needle in ("Comprehensiveness ↑", "Sufficiency ↓", "Deletion AOPC ↑", "No best K is selected",
                   "Every RFEM map is empty", "Near-zero-margin warning", "median (robust)"):
        assert needle in md
    tex = (METRICS / "summary_table.tex").read_text(encoding="utf-8")
    assert "$\\downarrow$" in tex and "Empty-map rate" in tex


@pytest.mark.parametrize("stem", ["fig1_metric_by_k", "fig2_comprehensiveness_sufficiency_distributions",
                                  "fig3_deletion_aopc", "fig4_rationale_by_k", "fig5_empty_map_and_retained_words",
                                  "fig6_bos_sink_and_empty_map_diagnostic"])
def test_summary_plots(stem):
    for ext in ("png", "pdf"):
        assert (PLOTS / f"{stem}.{ext}").stat().st_size > 10_000


def test_token_bars_and_mechanism_flag():
    manifest = read_json(PLOTS / "plot_manifest.json")
    assert manifest["non_bos_mass_below_threshold_all_pairs_k0"] is True
    reps = read_json(EXP / "config" / "representative_sentences.json")["ids"]
    assert len(reps) >= 10
    for sid in reps:
        assert (PLOTS / "token_bars" / f"token_bars_representative_{sid}.png").exists()
    for i in range(1, 11):
        assert (PLOTS / "token_bars" / f"token_bars_S1_S10_S{i}.png").exists()
    assert len(list(PLOTS.rglob("*.pdf"))) == 8
