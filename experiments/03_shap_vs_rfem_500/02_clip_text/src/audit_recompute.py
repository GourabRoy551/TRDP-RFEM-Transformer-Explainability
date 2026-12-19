"""Independent audit of the CLIP Text RFEM headline values (does not import evaluate_metrics or the SHAP code).

Recomputes with pandas and plain arithmetic:
  * comprehensiveness / sufficiency / deletion AOPC from the raw margins in perturbation_audit.csv;
  * rationale P / R / F1 from the selected word indices and rationale_reference_words.csv;
  * empty-map flags, retained fractions and "ranking = positional fallback" from the generator's word_level.csv;
  * near-zero-margin flags, robust medians and every headline mean in summary_by_k.csv.
Writes outputs/metrics/audit_recompute.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
METRICS = EXP / "outputs" / "metrics"
FULL = EXP / "outputs" / "values" / "full"
HEADLINE = ["comprehensiveness", "sufficiency", "deletion_aopc", "rationale_precision", "rationale_recall", "rationale_f1"]
TOL = 1e-9


def kfmt(series):
    return series.map(lambda v: f"{float(v):.1f}")


def main(metrics_dir: Path = METRICS) -> int:
    ps = pd.read_csv(metrics_dir / "per_sentence_metrics.csv", na_values=["NA"], keep_default_na=False)
    summary = pd.read_csv(metrics_dir / "summary_by_k.csv")
    audit = pd.read_csv(metrics_dir / "perturbation_audit.csv", keep_default_na=False)
    refs = pd.read_csv(metrics_dir / "rationale_reference_words.csv")
    words = pd.read_csv(FULL / "word_level.csv", keep_default_na=False)
    for frame in (ps, audit, words, summary):
        frame["k"] = kfmt(frame["k"])
    results, failures = {}, []

    def check(name, ok, detail=None):
        results[name] = {"passed": bool(ok), **({"detail": detail} if detail is not None else {})}
        if not ok:
            failures.append(name)

    check("rows_500_per_k", ps.groupby("k").size().eq(500).all() and len(ps) == 2000)
    check("unique_sentence_per_k", not ps.duplicated(["k", "sentence_id"]).any())
    check("audit_rows_4_fractions", len(audit) == 8000)

    margins = ps.drop_duplicates("sentence_id").set_index("sentence_id")["original_margin"]
    S = float(margins.abs().mean())
    check("model_scale_matches", abs(S - ps["model_scale_mean_abs_decision_score"].iloc[0]) < 1e-15, S)
    near = (margins.abs() < 1e-3)
    check("near_zero_margin_flags", int(near.sum()) == 73
          and bool((ps.set_index("sentence_id")["near_zero_margin"] == near.reindex(ps["sentence_id"]).astype(int).values).all()),
          int(near.sum()))

    a = audit.merge(margins.rename("m0"), left_on="sentence_id", right_index=True)
    d = np.where(a["m0"] > 0, 1.0, -1.0)
    s0 = d * a["m0"]
    a["comp"] = s0 - d * a["comprehensiveness_margin"]
    a["suff"] = s0 - d * a["sufficiency_margin"]
    a["ndrop"] = a["comp"] / (np.abs(s0) + 1e-6)
    per = a.groupby(["k", "sentence_id"]).agg(comp=("comp", "mean"), suff=("suff", "mean"), aopc=("ndrop", "mean")).reset_index()
    m = ps.merge(per, on=["k", "sentence_id"])
    err = {"comprehensiveness": float((m["comprehensiveness"] - m["comp"] / S).abs().max()),
           "sufficiency": float((m["sufficiency"] - m["suff"] / S).abs().max()),
           "deletion_aopc": float((m["deletion_aopc"] - m["aopc"]).abs().max()),
           "comprehensiveness_raw": float((m["comprehensiveness_raw"] - m["comp"]).abs().max()),
           "sufficiency_raw": float((m["sufficiency_raw"] - m["suff"]).abs().max())}
    # AOPC divides by |s(x)| down to 7.9e-6, so allow float64 relative error there
    aopc_rel = float(((m["deletion_aopc"] - m["aopc"]).abs() / m["aopc"].abs().clip(lower=1.0)).max())
    check("faithfulness_recomputed_from_raw_margins",
          max(err["comprehensiveness"], err["sufficiency"], err["comprehensiveness_raw"], err["sufficiency_raw"]) < 1e-9
          and aopc_rel < 1e-9, {**err, "deletion_aopc_relative": aopc_rel})

    ref_sets = refs[refs["is_reference"] == 1].groupby("sentence_id")["word_index"].apply(set).to_dict()

    def prf(row):
        ref = ref_sets.get(row["sentence_id"])
        if not ref:
            return pd.Series({"p": np.nan, "r": np.nan, "f": np.nan})
        top = {int(x) for x in str(row["top_word_indices"]).split()}
        hits = len(top & ref)
        p, r = hits / len(top), hits / len(ref)
        return pd.Series({"p": p, "r": r, "f": 0.0 if hits == 0 else 2 * p * r / (p + r)})

    a[["p", "r", "f"]] = a.apply(prf, axis=1)
    rat = a.groupby(["k", "sentence_id"])[["p", "r", "f"]].mean().reset_index()
    m2 = ps.merge(rat, on=["k", "sentence_id"])
    ev = m2["rationale_evaluated"] == 1
    rerr = {c: float((m2.loc[ev, c] - m2.loc[ev, s]).abs().max())
            for c, s in (("rationale_precision", "p"), ("rationale_recall", "r"), ("rationale_f1", "f"))}
    check("rationale_recomputed_from_indices", max(rerr.values()) < 1e-12, rerr)
    check("rationale_na_exactly_for_unreferenced", bool(m2.loc[~ev, "rationale_f1"].isna().all()) and int(ev.sum()) == 468 * 4)

    content = words[words["is_content"] == 1].copy()
    content["score"] = content["score"].astype(float)
    g = content.groupby(["k", "sentence_id"]).agg(n=("score", "size"), nz=("score", lambda s: int((s != 0).sum()))).reset_index()
    m3 = ps.merge(g, on=["k", "sentence_id"])
    check("empty_flags_match_word_scores", bool((m3["is_empty"] == (m3["nz"] == 0).astype(int)).all()) and len(m3) == 2000)
    check("retained_fraction_matches_word_scores", float((m3["retained_word_fraction"] - m3["nz"] / m3["n"]).abs().max()) < 1e-12)
    positional = a.groupby(["k", "sentence_id"]).apply(
        lambda x: all(str(t) == " ".join(map(str, sorted(int(i) for i in str(t).split()))) for t in x["top_word_indices"]),
        include_groups=False)
    first_k = a.merge(content.groupby(["k", "sentence_id"])["unit_index"].apply(list).rename("content_units").reset_index(),
                      on=["k", "sentence_id"])
    first_k["is_first_k"] = first_k.apply(
        lambda r: [int(i) for i in str(r["top_word_indices"]).split()] == r["content_units"][: int(r["top_k"])], axis=1)
    check("every_selection_is_first_k_content_words", bool(first_k["is_first_k"].all()) and bool(positional.all())
          and bool((ps["ranking_equals_positional"] == 1).all()))
    check("all_maps_empty", bool((ps["is_empty"] == 1).all()))

    head_err, recomputed = {}, []
    for k, sub in ps.groupby("k"):
        row = summary[summary["k"] == k].iloc[0]
        entry = {"k": k}
        for col in HEADLINE:
            entry[col] = float(sub[col].dropna().mean())
            head_err[f"{k}/{col}"] = abs(entry[col] - float(row[col]))
        for col in ("comprehensiveness", "sufficiency", "deletion_aopc"):
            entry[f"{col}_median"] = float(sub[col].median())
            head_err[f"{k}/{col}_median"] = abs(entry[f"{col}_median"] - float(row[f"{col}_median"]))
            entry[f"{col}_mean_excluding_near_zero_margin"] = float(sub.loc[sub["near_zero_margin"] == 0, col].mean())
            head_err[f"{k}/{col}_excl"] = abs(entry[f"{col}_mean_excluding_near_zero_margin"]
                                              - float(row[f"{col}_mean_excluding_near_zero_margin"]))
        for col, src in (("empty_map_rate", "is_empty"), ("retained_word_fraction_mean", "retained_word_fraction"),
                         ("bos_sink_mass_mean", "bos_sink_mass_fraction")):
            entry[col] = float(sub[src].mean())
            head_err[f"{k}/{col}"] = abs(entry[col] - float(row[col]))
        recomputed.append(entry)
    check("headline_means_and_medians_reproduced", max(head_err.values()) < TOL, max(head_err.values()))
    cols = [c for c in ps.columns if c in ("comprehensiveness", "sufficiency", "deletion_aopc")]
    identical = all(np.array_equal(ps[ps["k"] == "0.0"][c].to_numpy(), ps[ps["k"] == k][c].to_numpy())
                    for k in ("0.3", "0.5", "1.0") for c in cols)
    check("metrics_identical_across_k_as_expected_for_empty_maps", identical)
    check("faithfulness_metrics_finite", bool(np.isfinite(ps[cols].to_numpy()).all()))
    progress = json.loads((FULL / "progress.json").read_text(encoding="utf-8"))
    check("generation_complete_zero_failures", progress["status"] == "complete" and progress["complete"] == 500
          and not progress["failures"] and not list((FULL / "failures").glob("*.json")))

    out = {"all_checks_passed": not failures, "failures": failures, "checks": results, "model_scale": S,
           "recomputed_headline": recomputed}
    (metrics_dir / "audit_recompute.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name, r in results.items():
        print(f"{'PASS' if r['passed'] else 'FAIL'} {name}" + (f"  {r.get('detail')}" if "detail" in r else ""))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else METRICS))
