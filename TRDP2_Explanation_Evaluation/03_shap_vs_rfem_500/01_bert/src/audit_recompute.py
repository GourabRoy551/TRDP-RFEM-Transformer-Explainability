"""Independent audit of the BERT RFEM headline values (does not import evaluate_metrics or the SHAP code).

Recomputes, with pandas and plain arithmetic:
  * comprehensiveness / sufficiency / deletion AOPC from the raw margins in perturbation_audit.csv and the original
    margins, using the published formulas (d = sign of margin, s = d*m, S = mean |m| over the 500 sentences);
  * rationale P / R / F1 from the selected word indices and rationale_reference_words.csv;
  * empty-map flags and retained-word fractions from the generator's word_level.csv;
  * every headline mean in summary_by_k.csv from per_sentence_metrics.csv.
Writes outputs/metrics/audit_recompute.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
METRICS = EXP / "outputs" / "metrics"
FULL = EXP / "outputs" / "values" / "full"
FRACTIONS = {"f10": 0.1, "f20": 0.2, "f30": 0.3, "f50": 0.5}
HEADLINE = ["comprehensiveness", "sufficiency", "deletion_aopc", "rationale_precision", "rationale_recall", "rationale_f1"]
TOL = 1e-9


def main(metrics_dir: Path = METRICS) -> int:
    ps = pd.read_csv(metrics_dir / "per_sentence_metrics.csv", na_values=["NA"], keep_default_na=False)
    summary = pd.read_csv(metrics_dir / "summary_by_k.csv")
    audit = pd.read_csv(metrics_dir / "perturbation_audit.csv", keep_default_na=False)
    refs = pd.read_csv(metrics_dir / "rationale_reference_words.csv")
    words = pd.read_csv(FULL / "word_level.csv", keep_default_na=False)
    results, failures = {}, []

    def check(name, ok, detail=None):
        results[name] = {"passed": bool(ok), **({"detail": detail} if detail is not None else {})}
        if not ok:
            failures.append(name)

    ps["k"] = ps["k"].map(lambda v: f"{float(v):.1f}")
    audit["k"] = audit["k"].map(lambda v: f"{float(v):.1f}")
    words["k"] = words["k"].map(lambda v: f"{float(v):.1f}")
    check("rows_500_per_variant_k", ps.groupby(["variant", "k"]).size().eq(500).all() and len(ps) == 4000)
    check("unique_sentence_per_variant_k", not ps.duplicated(["variant", "k", "sentence_id"]).any())
    check("audit_rows_4_fractions", len(audit) == 16000)

    # 1. comprehensiveness / sufficiency / AOPC from raw margins
    margins = ps.drop_duplicates("sentence_id").set_index("sentence_id")["original_margin"]
    S = float(margins.abs().mean())
    check("model_scale_matches", abs(S - ps["model_scale_mean_abs_decision_score"].iloc[0]) < TOL, S)
    a = audit.merge(margins.rename("m0"), left_on="sentence_id", right_index=True)
    d = np.where(a["m0"] > 0, 1.0, -1.0)
    s0 = d * a["m0"]
    a["comp"] = s0 - d * a["comprehensiveness_margin"]
    a["suff"] = s0 - d * a["sufficiency_margin"]
    a["ndrop"] = a["comp"] / (np.abs(s0) + 1e-6)
    per = a.groupby(["variant", "k", "sentence_id"]).agg(comp=("comp", "mean"), suff=("suff", "mean"),
                                                        aopc=("ndrop", "mean")).reset_index()
    m = ps.merge(per, on=["variant", "k", "sentence_id"])
    err = {"comprehensiveness": float((m["comprehensiveness"] - m["comp"] / S).abs().max()),
           "sufficiency": float((m["sufficiency"] - m["suff"] / S).abs().max()),
           "deletion_aopc": float((m["deletion_aopc"] - m["aopc"]).abs().max())}
    check("faithfulness_recomputed_from_raw_margins", max(err.values()) < 1e-9, err)

    # 2. rationale from selected indices and the reference list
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
    rat = a.groupby(["variant", "k", "sentence_id"])[["p", "r", "f"]].mean().reset_index()
    m2 = ps.merge(rat, on=["variant", "k", "sentence_id"])
    evaluated = m2["rationale_evaluated"] == 1
    rerr = {col: float((m2.loc[evaluated, col] - m2.loc[evaluated, src]).abs().max())
            for col, src in (("rationale_precision", "p"), ("rationale_recall", "r"), ("rationale_f1", "f"))}
    check("rationale_recomputed_from_indices", max(rerr.values()) < 1e-12, rerr)
    check("rationale_na_exactly_for_unreferenced", bool((m2.loc[~evaluated, "rationale_f1"].isna()).all())
          and int(evaluated.sum()) == 468 * 8)

    # 3. empty maps and retained fraction from the generator's word scores
    content = words[words["is_content"] == 1].copy()
    content["score"] = content["score"].astype(float)
    g = content.groupby(["variant", "k", "sentence_id"]).agg(n=("score", "size"),
                                                             nz=("score", lambda s: int((s != 0).sum()))).reset_index()
    g["empty"] = (g["nz"] == 0).astype(int)
    g["retained"] = g["nz"] / g["n"]
    m3 = ps.merge(g, on=["variant", "k", "sentence_id"])
    check("empty_flags_match_word_scores", bool((m3["is_empty"] == m3["empty"]).all()) and len(m3) == 4000)
    check("retained_fraction_matches_word_scores", float((m3["retained_word_fraction"] - m3["retained"]).abs().max()) < 1e-12)
    zero_sel = a.groupby(["variant", "k", "sentence_id"]).apply(
        lambda x: x["zero_score_selected"].sum() / x["top_k"].sum(), include_groups=False).rename("zs").reset_index()
    m4 = ps.merge(zero_sel, on=["variant", "k", "sentence_id"])
    check("zero_score_selected_fraction_matches", float((m4["zero_score_selected_fraction"] - m4["zs"]).abs().max()) < 1e-12)

    # 4. headline means from per-sentence rows
    summary["k"] = summary["k"].map(lambda v: f"{float(v):.1f}")
    head_err, recomputed = {}, []
    for (variant, k), sub in ps.groupby(["variant", "k"]):
        row = summary[(summary["variant"] == variant) & (summary["k"] == k)].iloc[0]
        entry = {"variant": variant, "k": k}
        for col in HEADLINE:
            value = float(sub[col].dropna().mean())
            entry[col] = value
            head_err[f"{variant}/{k}/{col}"] = abs(value - float(row[col]))
        entry["empty_map_rate"] = float(sub["is_empty"].mean())
        entry["retained_word_fraction_mean"] = float(sub["retained_word_fraction"].mean())
        entry["tied_ranking_rate"] = float(sub["any_boundary_tie"].mean())
        for col in ("empty_map_rate", "retained_word_fraction_mean", "tied_ranking_rate"):
            head_err[f"{variant}/{k}/{col}"] = abs(entry[col] - float(row[col]))
        recomputed.append(entry)
    check("headline_means_reproduced", max(head_err.values()) < TOL, max(head_err.values()))

    finite = ps[[c for c in ps.columns if ps[c].dtype.kind == "f" and not c.startswith("rationale")]]
    check("non_rationale_metrics_finite", bool(np.isfinite(finite.to_numpy()).all()))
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
