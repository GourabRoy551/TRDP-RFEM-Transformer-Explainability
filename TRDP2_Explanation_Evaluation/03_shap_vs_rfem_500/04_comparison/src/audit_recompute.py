"""Independent recomputation of every headline value (SHAP and RFEM, all models and K) from the lowest-level files.

Does not import build_comparison or any SHAP/RFEM metric module. Sources:
  text   : perturbation_audit.csv (raw margins and selected word indices) + rationale_reference_words.csv for SHAP and
           RFEM; SHAP word values (records) and RFEM word_level.csv for empty/retained;
  vision : curve_points.csv + per-image original score for AUC/AOPC; raw 7x7 grids (SHAP npz, RFEM patch_level.csv),
           SHAP crop boxes and frozen approved boxes for pointing; grids for empty/retained.
Compares with summary_tables.csv and checks every paired mean difference against the per-sample join.
Writes comparison/logs/audit_recompute.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COMP, EXPERIMENTS, K_KEYS, SHAP_TEXT_KEY, TEXT_SHAP, TEXT_SHAP_METRICS, VISION_SHAP_METRICS,  # noqa: E402
                    VISION_SHAP_VALUES, jsonl, read_csv)

FRACTIONS = 4
EPS = 1e-6
results: dict[str, dict] = {}


def record(name, ok, detail=None):
    results[name] = {"passed": bool(ok), **({"detail": detail} if detail is not None else {})}


def text_from_audit(audit_rows, ref_sets, ids):
    """Per-sentence comp/suff/AOPC (scaled by S) and P/R/F1 from raw margins and selected indices."""
    by = {}
    for r in audit_rows:
        by.setdefault(r["sentence_id"], []).append(r)
    m0 = {sid: float(by[sid][0]["original_margin"]) for sid in ids}
    S = float(np.mean([abs(v) for v in m0.values()]))
    out = {}
    for sid in ids:
        rows = by[sid]
        assert len(rows) == FRACTIONS
        d = 1.0 if m0[sid] > 0 else -1.0
        s = d * m0[sid]
        comp_col = "comprehensiveness_margin_stored" if "comprehensiveness_margin_stored" in rows[0] else "comprehensiveness_margin"
        comp = [s - d * float(r[comp_col]) for r in rows]
        suff = [s - d * float(r["sufficiency_margin"]) for r in rows]
        entry = {"comprehensiveness": np.mean(comp) / S, "sufficiency": np.mean(suff) / S,
                 "deletion_aopc": np.mean([c / (abs(s) + EPS) for c in comp])}
        ref = ref_sets.get(sid)
        if ref:
            prf = []
            for r in rows:
                top = {int(x) for x in r["top_word_indices"].split()}
                hits = len(top & ref)
                p, rc = hits / len(top), hits / len(ref)
                prf.append((p, rc, 0.0 if hits == 0 else 2 * p * rc / (p + rc)))
            entry.update({"rationale_precision": np.mean([x[0] for x in prf]), "rationale_recall": np.mean([x[1] for x in prf]),
                          "rationale_f1": np.mean([x[2] for x in prf])})
        out[sid] = entry
    return out


def main() -> int:
    table = read_csv(COMP / "summary_tables.csv")
    get = lambda model, row, col: float(next(t for t in table if t["model"] == model and t["row"] == row)[col])  # noqa: E731
    ids = [r["sentence_id"] for r in read_csv(EXPERIMENTS["bert"] / "data" / "evaluation_500.csv")]
    refs = read_csv(TEXT_SHAP_METRICS / "outputs" / "rationale_reference_words.csv")
    ref_sets = {}
    for r in refs:
        if r["is_reference"] == "1":
            ref_sets.setdefault(r["sentence_id"], set()).add(int(r["word_index"]))
    max_err = {}
    shap_audit = read_csv(TEXT_SHAP_METRICS / "outputs" / "perturbation_audit.csv")
    for key in ("bert", "clip_text"):
        columns = {"SHAP": text_from_audit([r for r in shap_audit if r["model"] == SHAP_TEXT_KEY[key]], ref_sets, ids)}
        rfem_audit = read_csv(EXPERIMENTS[key] / "outputs" / "metrics" / "perturbation_audit.csv")
        for k in K_KEYS:
            rows = [r for r in rfem_audit if r["variant"] == "literal_trdp1" and r["k"] == k]
            # RFEM audit stores original margins only in per-sentence rows of the SHAP run; attach them
            margins = {r["sentence_id"]: r["original_margin"] for r in shap_audit if r["model"] == SHAP_TEXT_KEY[key]}
            for r in rows:
                r["original_margin"] = margins[r["sentence_id"]]
            columns[f"RFEM K={k}"] = text_from_audit(rows, ref_sets, ids)
        for col, values in columns.items():
            for metric in ("comprehensiveness", "sufficiency", "deletion_aopc", "rationale_precision", "rationale_recall",
                           "rationale_f1"):
                vals = [v[metric] for v in values.values() if metric in v]
                if metric.startswith("rationale"):
                    assert len(vals) == 468
                mine = float(np.mean(vals))
                err = abs(mine - get(key, metric, col))
                if metric == "deletion_aopc":
                    err = err / max(1.0, abs(mine))
                max_err[f"{key}/{col}/{metric}"] = err
        # empty-map rate and retained fraction
        shap_rec = {r["sentence_id"]: r for r in jsonl(TEXT_SHAP / "outputs" / "checkpoints" / f"{SHAP_TEXT_KEY[key]}_shap_records.jsonl")}
        nz = [[v[2] for v, c in zip(shap_rec[s]["word_values"], shap_rec[s]["is_content"]) if c] for s in ids]
        max_err[f"{key}/SHAP/empty"] = abs(np.mean([all(x == 0 for x in n) for n in nz]) - get(key, "empty_map_rate", "SHAP"))
        max_err[f"{key}/SHAP/retained"] = abs(np.mean([np.mean([x != 0 for x in n]) for n in nz]) - get(key, "retained_fraction", "SHAP"))
        words = read_csv(EXPERIMENTS[key] / "outputs" / "values" / "full" / "word_level.csv")
        for k in K_KEYS:
            per = {}
            for w in words:
                if w["variant"] == "literal_trdp1" and f"{float(w['k']):.1f}" == k and w["is_content"] == "1":
                    per.setdefault(w["sentence_id"], []).append(float(w["score"]))
            max_err[f"{key}/K{k}/empty"] = abs(np.mean([all(x == 0 for x in per[s]) for s in ids]) - get(key, "empty_map_rate", f"RFEM K={k}"))
            max_err[f"{key}/K{k}/retained"] = abs(np.mean([np.mean([x != 0 for x in per[s]]) for s in ids]) - get(key, "retained_fraction", f"RFEM K={k}"))

    # vision
    image_ids = [r["image_id"] for r in read_csv(EXPERIMENTS["clip_vision"] / "data" / "images.csv")]
    crops = {r["image_id"]: [float(v) for v in r["crop_box_original"].split(";")] for r in read_csv(VISION_SHAP_VALUES / "image_summary.csv")}
    boxes = {}
    for r in read_csv(VISION_SHAP_METRICS / "annotations" / "pointing_game_boxes.csv"):
        if r["status"] == "approved":
            boxes.setdefault(r["image_id"], []).append([float(r[c]) for c in ("x0", "y0", "x1", "y1")])
    shap_original = {r["image_id"]: float(r["original_score"]) for r in read_csv(VISION_SHAP_METRICS / "outputs" / "per_image_metrics.csv")}
    rfem_original = {r["image_id"]: float(r["original_score"]) for r in read_csv(EXPERIMENTS["clip_vision"] / "outputs" / "metrics" / "per_image_metrics.csv") if r["k"] == "0.0"}

    def curve_metrics(curve_rows, original, key_k=None):
        by = {}
        for r in curve_rows:
            if key_k is not None and r["k"] != key_k:
                continue
            by.setdefault(r["image_id"], []).append((int(r["step"]), float(r["deletion_score"]), float(r["insertion_score"])))
        x = np.arange(50) / 49
        d_auc, i_auc, aopc = [], [], []
        for iid in image_ids:
            pts = sorted(by[iid])
            d = np.asarray([p[1] for p in pts])
            i = np.asarray([p[2] for p in pts])
            d_auc.append(np.trapezoid(d, x))
            i_auc.append(np.trapezoid(i, x))
            aopc.append(np.mean([original[iid] - d[s] for s in (5, 10, 15, 25)]))
        return float(np.mean(d_auc)), float(np.mean(i_auc)), float(np.mean(aopc))

    def pointing(grids):
        hits15, hits0 = [], []
        for iid in image_ids:
            g = np.abs(np.asarray(grids[iid], dtype=np.float64).reshape(-1))
            top = int(np.argsort(-g, kind="stable")[0])
            row, col = divmod(top, 7)
            l, t, r, b = crops[iid]
            px, py = l + (col + 0.5) * 32 * (r - l) / 224, t + (row + 0.5) * 32 * (b - t) / 224
            vis = [(max(x0, l), max(y0, t), min(x1, r), min(y1, b)) for x0, y0, x1, y1 in boxes[iid]]
            vis = [v for v in vis if v[0] < v[2] and v[1] < v[3]]
            hits15.append(any(x0 - 15 <= px <= x1 + 15 and y0 - 15 <= py <= y1 + 15 for x0, y0, x1, y1 in vis))
            hits0.append(any(x0 <= px <= x1 and y0 <= py <= y1 for x0, y0, x1, y1 in vis))
        return float(np.mean(hits15)), float(np.mean(hits0))

    arrays = np.load(VISION_SHAP_VALUES / "shap_arrays.npz")
    shap_grids = {iid: arrays[f"{iid}_patch_shap"] for iid in image_ids}
    shap_curves = read_csv(VISION_SHAP_METRICS / "outputs" / "curve_points.csv")
    cols = {"SHAP": (curve_metrics(shap_curves, shap_original), pointing(shap_grids),
                     float(np.mean([not np.any(shap_grids[i] != 0) for i in image_ids])),
                     float(np.mean([np.count_nonzero(shap_grids[i]) / 49 for i in image_ids])))}
    rfem_curves = read_csv(EXPERIMENTS["clip_vision"] / "outputs" / "metrics" / "curve_points.csv")
    patches = read_csv(EXPERIMENTS["clip_vision"] / "outputs" / "values" / "full" / "patch_level.csv")
    for k in K_KEYS:
        grids = {}
        for p in patches:
            if f"{float(p['k']):.1f}" == k:
                grids.setdefault(p["image_id"], [0.0] * 49)[int(p["patch_index"])] = float(p["score"])
        cols[f"RFEM K={k}"] = (curve_metrics(rfem_curves, rfem_original, k), pointing(grids),
                               float(np.mean([not any(grids[i]) for i in image_ids])),
                               float(np.mean([np.count_nonzero(grids[i]) / 49 for i in image_ids])))
    for col, ((dauc, iauc, aopc), (p15, p0), empty, retained) in cols.items():
        for row, value in (("deletion_auc", dauc), ("insertion_auc", iauc), ("aopc", aopc), ("pointing_hit", p15),
                           ("pointing_hit_strict", p0), ("empty_map_rate", empty), ("retained_fraction", retained)):
            max_err[f"clip_vision/{col}/{row}"] = abs(value - get("clip_vision", row, col))
    worst = max(max_err.values())
    record("every_headline_value_recomputed_from_lowest_level_files", worst < 1e-9,
           {"values_checked": len(max_err), "max_abs_error": worst,
            "worst": max(max_err, key=max_err.get)})
    record("headline_value_count", len(max_err) == 2 * 5 * 8 + 5 * 7, len(max_err))

    # paired mean differences vs per-sample join
    paired = read_csv(COMP / "paired_comparisons.csv")
    worst_p = 0.0
    for key in ("bert", "clip_text", "clip_vision"):
        data = read_csv(COMP / "data" / f"per_sample_{key}.csv")
        for p in [p for p in paired if p["model"] == key]:
            tag = f"{p['rfem_variant']}_k{p['k']}"
            pairs = [(float(r[f"shap_{p['metric']}"]), float(r[f"{tag}_{p['metric']}"])) for r in data
                     if r[f"shap_{p['metric']}"] != "NA"]
            raw = np.mean([b - a for a, b in pairs])
            imp = raw if p["direction"].startswith("higher") else -raw
            worst_p = max(worst_p, abs(imp - float(p["improvement_mean"])), abs(raw - float(p["rfem_minus_shap_mean"])))
            if p["metric"].startswith("pointing"):
                both = sum(a == 1 and b == 1 for a, b in pairs)
                so = sum(a == 1 and b == 0 for a, b in pairs)
                ro = sum(a == 0 and b == 1 for a, b in pairs)
                if (both, so, ro) != (int(p["hits_both"]), int(p["hits_shap_only"]), int(p["hits_rfem_only"])):
                    worst_p = float("inf")
    record("paired_means_and_hit_counts_recomputed", worst_p < 1e-12, worst_p)
    out = {"all_checks_passed": all(r["passed"] for r in results.values()), "checks": results}
    (COMP / "logs").mkdir(exist_ok=True)
    (COMP / "logs" / "audit_recompute.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name, r in results.items():
        print(("PASS " if r["passed"] else "FAIL ") + name, r.get("detail", ""))
    return 0 if out["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
