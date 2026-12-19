"""Prompt 09 comparison outputs: verification gates, table structure and directions, sign convention, paired data."""

import csv
import math
import sys
from pathlib import Path

import pytest

COMP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMP / "src"))
from common import K_KEYS, read_json  # noqa: E402


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_build_and_audit_gates():
    build = read_json(COMP / "logs" / "build_checks.json")
    assert build["all_checks_passed"] is True and len(build["checks"]) >= 60
    audit = read_json(COMP / "logs" / "audit_recompute.json")
    assert audit["all_checks_passed"] is True
    assert audit["checks"]["headline_value_count"]["detail"] == 115


def test_summary_table_structure_and_directions():
    table = rows(COMP / "summary_tables.csv")
    expected = {"bert": 8, "clip_text": 8, "clip_vision": 7}
    for model, n in expected.items():
        assert sum(r["model"] == model for r in table) == n
    lower = {"sufficiency", "deletion_auc"}
    for r in table:
        assert set(["SHAP"] + [f"RFEM K={k}" for k in K_KEYS]) <= set(r)
        if r["direction"] != "diagnostic":
            assert r["label"].endswith("↓" if r["row"] in lower else "↑"), r["label"]
            assert r["direction"] == ("lower" if r["row"] in lower else "higher")
        for c in ["SHAP"] + [f"RFEM K={k}" for k in K_KEYS]:
            assert math.isfinite(float(r[c]))
    md = (COMP / "summary_tables.md").read_text(encoding="utf-8")
    assert "No best K is selected" in md and "positional fallback" in md and "73 CLIP margins" in md
    tex = (COMP / "summary_tables.tex").read_text(encoding="utf-8")
    assert tex.count("\\begin{tabular}") == 3 and "$\\downarrow$" in tex


def test_paired_sign_convention_and_counts():
    paired = rows(COMP / "paired_comparisons.csv")
    assert {p["model"] for p in paired} == {"bert", "clip_text", "clip_vision"}
    for p in paired:
        raw, imp = float(p["rfem_minus_shap_mean"]), float(p["improvement_mean"])
        assert imp == pytest.approx(raw if p["direction"].startswith("higher") else -raw, abs=1e-15)
        assert float(p["improvement_ci95_low"]) <= imp <= float(p["improvement_ci95_high"])
        assert int(p["n_pairs"]) == (468 if p["metric"].startswith("rationale") else 500)
        if p["metric"].startswith("pointing"):
            assert sum(int(p[c]) for c in ("hits_both", "hits_shap_only", "hits_rfem_only", "hits_neither")) == 500
            assert 0 <= float(p["mcnemar_exact_p"]) <= 1
    sens = [p for p in paired if p["rfem_variant"] == "bert_value_preserving"]
    assert sens and all(p["role"] == "sensitivity" and p["model"] == "bert" for p in sens)


def test_per_sample_joins():
    for name, key in (("bert", "sentence_id"), ("clip_text", "sentence_id"), ("clip_vision", "image_id")):
        data = rows(COMP / "data" / f"per_sample_{name}.csv")
        ids = [r[key] for r in data]
        assert len(ids) == 500 == len(set(ids))


def test_runtime_separates_generation_and_rescoring():
    runtime = rows(COMP / "data" / "runtime_comparison.csv")
    assert {r["stage"] for r in runtime} == {"explanation_generation", "metric_rescoring"}
    assert len(runtime) == 12


@pytest.mark.parametrize("stem", ["fig1_overview_bert", "fig1_overview_clip_text", "fig1_overview_clip_vision",
                                  "fig2_paired_improvement_vs_k_bert", "fig2_paired_improvement_vs_k_clip_text",
                                  "fig2_paired_improvement_vs_k_clip_vision", "fig3_empty_map_and_sparsity",
                                  "fig4_vision_mean_faithfulness_curves", "fig7_runtime_and_cost"])
def test_summary_figures(stem):
    for ext in ("png", "pdf"):
        assert (COMP / "plots" / f"{stem}.{ext}").stat().st_size > 10_000


def test_paired_explanation_pages():
    assert len(list((COMP / "plots" / "paired_text").glob("*.png"))) >= 10
    assert len(list((COMP / "plots" / "paired_vision").glob("*.png"))) >= 10
    assert (COMP / "plots" / "fig5_paired_text_explanations.pdf").exists()
    assert (COMP / "plots" / "fig6_paired_vision_overlays.pdf").exists()
