"""Independent audit of the CLIP Vision RFEM metrics (imports neither evaluate_metrics nor any SHAP module).

Recomputes with pandas / NumPy and its own arithmetic:
  * deletion / insertion AUC (np.trapezoid over x = k/49) and AOPC (drops at k = 5, 10, 15, 25) from curve_points.csv;
  * the top patch from the generator's patch scores (descending, ties by index), its centre in original pixels, and
    the 15 px / 0 px pointing hits against the frozen boxes clipped to the SHAP crop;
  * empty-map flags, retained-patch fractions and 24,500 patch rows per K from patch_level.csv;
  * every headline mean in summary_by_k.csv from per_image_metrics.csv.
Writes outputs/metrics/audit_recompute.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
TRDP2 = EXP.parents[1]
METRICS = EXP / "outputs" / "metrics"
FULL = EXP / "outputs" / "values" / "full"
BOXES = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500_metrics" / "annotations" / "pointing_game_boxes.csv"
SHAP_SUMMARY = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500" / "outputs" / "values" / "clip_vision_coco_500" / "image_summary.csv"
TOL = 1e-12


def kfmt(s):
    return s.map(lambda v: f"{float(v):.1f}")


def main(metrics_dir: Path = METRICS) -> int:
    per = pd.read_csv(metrics_dir / "per_image_metrics.csv")
    summary = pd.read_csv(metrics_dir / "summary_by_k.csv")
    curves = pd.read_csv(metrics_dir / "curve_points.csv")
    patches = pd.read_csv(FULL / "patch_level.csv")
    for frame in (per, summary, curves, patches):
        frame["k"] = kfmt(frame["k"])
    results, failures = {}, []

    def check(name, ok, detail=None):
        results[name] = {"passed": bool(ok), **({"detail": detail} if detail is not None else {})}
        if not ok:
            failures.append(name)

    check("per_image_rows_500_per_k", per.groupby("k").size().eq(500).all() and len(per) == 2000)
    check("patch_rows_24500_per_k", patches.groupby("k").size().eq(24500).all())
    check("curves_50_steps_per_image_and_k", curves.groupby(["image_id", "k"]).size().eq(50).all()
          and curves.groupby(["image_id", "k"]).ngroups == 2000)

    curves = curves.sort_values(["image_id", "k", "step"])
    rec = []
    for (iid, k), g in curves.groupby(["image_id", "k"], sort=False):
        d, i = g["deletion_score"].to_numpy(), g["insertion_score"].to_numpy()
        x = np.arange(50) / 49
        rec.append({"image_id": iid, "k": k, "dauc": float(np.trapezoid(d, x)), "iauc": float(np.trapezoid(i, x)),
                    "d5": d[5], "d10": d[10], "d15": d[15], "d25": d[25],
                    "d0": d[0], "dend": d[-1], "iend": i[-1], "i0": i[0]})
    m = per.merge(pd.DataFrame(rec), on=["image_id", "k"])
    # AOPC (SHAP definition): drops are taken from the separately scored original f(x), not from the curve's first point
    m["aopc_re"] = sum(m["original_score"] - m[c] for c in ("d5", "d10", "d15", "d25")) / 4
    err = {"deletion_auc": float((m["deletion_auc"] - m["dauc"]).abs().max()),
           "insertion_auc": float((m["insertion_auc"] - m["iauc"]).abs().max()),
           "aopc": float((m["aopc"] - m["aopc_re"]).abs().max())}
    check("auc_aopc_recomputed_from_curves", max(err.values()) < 1e-12, err)
    # end points agree within the SHAP evaluation's rescore tolerance (batched vs single scoring)
    endpoint = {"deletion_start_vs_original": float((m["d0"] - m["original_score"]).abs().max()),
                "deletion_end_vs_blurred": float((m["dend"] - m["fully_blurred_score"]).abs().max()),
                "insertion_start_vs_blurred": float((m["i0"] - m["fully_blurred_score"]).abs().max()),
                "insertion_end_vs_original": float((m["iend"] - m["original_score"]).abs().max())}
    check("curve_endpoints_within_rescore_tolerance", max(endpoint.values()) <= 1e-5, endpoint)

    with SHAP_SUMMARY.open(encoding="utf-8") as stream:
        crops = {r["image_id"]: [float(v) for v in r["crop_box_original"].split(";")] for r in csv.DictReader(stream)}
    with BOXES.open(encoding="utf-8") as stream:
        boxes = {}
        for r in csv.DictReader(stream):
            if r["status"] == "approved":
                boxes.setdefault(r["image_id"], []).append([float(r[c]) for c in ("x0", "y0", "x1", "y1")])
    hits_err, top_err, n = 0, 0, 0
    for (iid, k), g in patches.groupby(["image_id", "k"]):
        scores = g.sort_values("patch_index")["score"].to_numpy(dtype=np.float64)
        top = int(sorted(range(49), key=lambda p: (-scores[p], p))[0])
        row, col = divmod(top, 7)
        l, t, r, b = crops[iid]
        px = l + (col + 0.5) * 32 * (r - l) / 224
        py = t + (row + 0.5) * 32 * (b - t) / 224
        visible = []
        for x0, y0, x1, y1 in boxes[iid]:
            cx0, cy0, cx1, cy1 = max(x0, l), max(y0, t), min(x1, r), min(y1, b)
            if cx0 < cx1 and cy0 < cy1:
                visible.append((cx0, cy0, cx1, cy1))
        hit = lambda tol: int(any(x0 - tol <= px <= x1 + tol and y0 - tol <= py <= y1 + tol for x0, y0, x1, y1 in visible))  # noqa: E731
        stored = per[(per["image_id"] == iid) & (per["k"] == k)].iloc[0]
        top_err += int(stored["top_patch_index"] != top
                       or abs(stored["top_centre_x_original_image"] - px) > 1e-9
                       or abs(stored["top_centre_y_original_image"] - py) > 1e-9)
        hits_err += int(stored["pointing_hit"] != hit(15.0) or stored["pointing_hit_strict"] != hit(0.0))
        n += 1
    check("top_patch_and_centre_recomputed", top_err == 0 and n == 2000, top_err)
    check("pointing_hits_recomputed", hits_err == 0, hits_err)

    g = patches.groupby(["image_id", "k"])["score"].agg(nz=lambda s: int((s != 0).sum())).reset_index()
    m3 = per.merge(g, on=["image_id", "k"])
    check("empty_flags_and_retained_fraction", bool((m3["is_empty"] == (m3["nz"] == 0).astype(int)).all())
          and float((m3["retained_patch_fraction"] - m3["nz"] / 49).abs().max()) < TOL)

    head_err = {}
    for k, sub in per.groupby("k"):
        row = summary[summary["k"] == k].iloc[0]
        for col in ("deletion_auc", "insertion_auc", "aopc", "pointing_hit", "pointing_hit_strict", "empty_map_rate",
                    "retained_patch_fraction_mean"):
            src = {"empty_map_rate": "is_empty", "retained_patch_fraction_mean": "retained_patch_fraction"}.get(col, col)
            head_err[f"{k}/{col}"] = abs(float(sub[src].mean()) - float(row[col]))
        head_err[f"{k}/pointing_hits"] = abs(int(sub["pointing_hit"].sum()) - int(row["pointing_hits"]))
    check("headline_means_reproduced", max(head_err.values()) < 1e-12, max(head_err.values()))
    same = all(np.array_equal(per[per["k"] == "0.5"][c].to_numpy(), per[per["k"] == "1.0"][c].to_numpy())
               for c in ("deletion_auc", "insertion_auc", "aopc", "pointing_hit"))
    check("k05_k10_identical_as_expected_for_all_empty_maps", same and bool((per[per["k"] != "0.0"]["is_empty"].sum()) >= 999))
    check("metrics_finite", bool(np.isfinite(per[["deletion_auc", "insertion_auc", "aopc"]].to_numpy()).all()))
    progress = json.loads((FULL / "progress.json").read_text(encoding="utf-8"))
    check("generation_complete_zero_failures", progress["status"] == "complete" and progress["complete"] == 500
          and not progress["failures"] and not list((FULL / "failures").glob("*.json")))
    out = {"all_checks_passed": not failures, "failures": failures, "checks": results}
    (metrics_dir / "audit_recompute.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name, r in results.items():
        print(f"{'PASS' if r['passed'] else 'FAIL'} {name}" + (f"  {r.get('detail')}" if "detail" in r else ""))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else METRICS))
