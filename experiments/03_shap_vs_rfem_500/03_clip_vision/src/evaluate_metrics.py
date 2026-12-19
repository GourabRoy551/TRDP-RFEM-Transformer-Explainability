"""CLIP Vision RFEM: deletion AUC, insertion AUC, AOPC, pointing (15 px) and strict pointing (0 px) per K.

Reused read-only, never reimplemented (both SHAP folders hashed before and after):
  clip_vision_shap_500_metrics/src : vision_metrics (rank_patches, fraction_count, deletion_images,
      insertion_images, curve_auc, clip_box, pointing_hit, aopc), pointing_geometry.patch_centre,
      run_vision_metrics.load_author_boxes (frozen, author-approved boxes + coverage checks)
  clip_vision_shap_500/src         : model_wrapper (CLIPVisionModelWithProjection, CLIPImageProcessor,
      prepare_model_input, ClipImageSimilarity self-embedding cosine target), patch_aggregation.box_blur
      (128x128 blurred baseline), run_shap.load_config / load_images / BatchedScorer
Only the ranking input changes: ``rank_patches`` receives the RFEM 7x7 grid (all >= 0, so |value| = value and
ties go to the lower patch index) instead of the SHAP grid. Crop boxes for pointing are the SHAP run's stored
``crop_box_original`` values, exactly as the SHAP evaluation used them.

Harness check: the same code fed the stored SHAP grids must reproduce SHAP's stored per-image metrics.

Run (from rfem_500_experiments/):
    & '__RFEM_PYTHON__' clip_vision_rfem_500\\src\\evaluate_metrics.py [--out outputs/metrics]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
TRDP2 = ROOT.parent
METRICS_SRC = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500_metrics" / "src"
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(METRICS_SRC))

import shap  # noqa: F401,E402  (the SHAP evaluation imports shap before torch)
import numpy as np  # noqa: E402

from source_link import ROOT as METRICS_ROOT, SOURCE_ROOT, file_hashes, load_own_config  # noqa: E402
from vision_metrics import (aopc, clip_box, curve_auc, deletion_images, fraction_count,  # noqa: E402
                            insertion_images, pointing_hit, rank_patches)
from pointing_geometry import patch_centre  # noqa: E402
import run_shap  # noqa: E402
import run_vision_metrics as rvm  # noqa: E402
from model_wrapper import ClipImageSimilarity, choose_device, load_model_and_processor, load_rgb, prepare_model_input  # noqa: E402
from patch_aggregation import box_blur  # noqa: E402

from generate import PRIMARY, image_rows, load_settings  # noqa: E402
from p01_paths import read_json, sha256_file, utc_now, write_json  # noqa: E402

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
METRICS = {"deletion_auc": ("Deletion AUC", "lower"), "insertion_auc": ("Insertion AUC", "higher"),
           "aopc": ("AOPC", "higher"), "pointing_hit": ("Pointing accuracy, 15 px", "higher"),
           "pointing_hit_strict": ("Pointing accuracy, strict 0 px", "higher")}


def fl(f: float) -> str:
    return f"f{int(round(f * 100)):02d}"


def write_csv(path: Path, rows: list[dict]) -> None:
    rvm.write_csv(path, rows)


def load_records(settings: dict) -> list[dict]:
    out = []
    for row in image_rows():
        rec = read_json(EXP / "outputs" / "values" / "full" / "records" / f"{row['image_id']}.json")
        if rec["settings_signature"] != settings["signature"] or rec["image_sha256"] != row["sha256"]:
            raise RuntimeError(f"{row['image_id']}: record does not match the frozen settings/input")
        out.append(rec)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/metrics")
    args = parser.parse_args(argv)
    out_dir = EXP / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log_lines: list[str] = []

    def log(msg):
        line = f"[{utc_now()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    own = load_own_config()
    source_config = run_shap.load_config(SOURCE_ROOT / "config.json")
    run_name = own["source_run_name"]
    values_dir = SOURCE_ROOT / "outputs" / "values" / run_name
    stored_config = json.loads((values_dir / "config.json").read_text(encoding="utf-8"))
    shap_summary = {r["image_id"]: r for r in rvm.read_csv(values_dir / "image_summary.csv")}
    shap_metrics = {r["image_id"]: r for r in rvm.read_csv(METRICS_ROOT / "outputs" / "per_image_metrics.csv")}
    shap_curves: dict[str, dict[str, list[float]]] = {}
    for r in rvm.read_csv(METRICS_ROOT / "outputs" / "curve_points.csv"):
        c = shap_curves.setdefault(r["image_id"], {"deletion": [], "insertion": []})
        c["deletion"].append(float(r["deletion_score"]))
        c["insertion"].append(float(r["insertion_score"]))
    arrays = np.load(values_dir / "shap_arrays.npz")
    hashes_before = (file_hashes(SOURCE_ROOT), file_hashes(METRICS_ROOT))
    fractions = [float(v) for v in own["aopc_fractions"]]
    patch_size, blur_kernel = int(stored_config["patch_size"]), int(stored_config["blur_kernel"])
    tol_px, strict_px = float(own["pointing_game"]["tolerance_px"]), float(own["pointing_game"]["strict_tolerance_px"])
    rescore_tol = float(own["rescore_tolerance"])

    settings = load_settings("cpu")
    rows = image_rows()
    records = load_records(settings)
    frozen = run_shap.load_images(SOURCE_ROOT / source_config["input_path"], check_hashes=True)
    progress = read_json(EXP / "outputs" / "values" / "full" / "progress.json")
    checks = {
        "fractions_equal_shap_evaluation": fractions == [0.1, 0.2, 0.3, 0.5],
        "blur_kernel_128_patch_32": (blur_kernel, patch_size) == (128, 32),
        "generation_complete_no_failures": progress["status"] == "complete" and progress["complete"] == 500
        and not progress["failures"],
        "rfem_records_500_in_frozen_order": [r["image_id"] for r in records] == [i["image_id"] for i in frozen],
        "image_hashes_verified_by_shap_loader": len(frozen) == 500,
    }
    author_boxes, box_info = rvm.load_author_boxes(own, [i["image_id"] for i in frozen])
    for name in ("all_rows_reviewed", "every_image_reviewed", "one_target_per_image", "no_image_excluded",
                 "csv_matches_frozen_sha256"):
        checks[f"pointing_boxes_{name}"] = box_info[name]

    # rankings: RFEM per K (must equal the generator's stored ranking) and SHAP for the harness
    orders: dict[tuple[str, str], list[int]] = {}
    for rec in records:
        for key in K_KEYS:
            e = rec["rfem"]["variants"][PRIMARY]["per_k"][key]
            grid = np.asarray(e["patch_grid"], dtype=np.float64)
            order = rank_patches(grid)
            if order != e["ranking"]:
                raise RuntimeError(f"{rec['image_id']}/K{key}: ranking differs from the generator")
            orders[(rec["image_id"], key)] = order
        orders[(rec["image_id"], "shap")] = rank_patches(np.asarray(arrays[f"{rec['image_id']}_patch_shap"]))

    import torch

    device = choose_device(str(source_config.get("device", "auto")))
    torch.manual_seed(int(source_config["seed"]))
    model, processor = load_model_and_processor(source_config["model_name"], device, local_files_only=True)
    params_before = sum(float(p.detach().double().sum()) for p in model.parameters())
    scorer = ClipImageSimilarity(model, processor, device)
    batched = run_shap.BatchedScorer(scorer, int(source_config["batch_size"]))
    t0 = time.perf_counter()
    curves: dict[tuple[str, str], dict] = {}
    base_scores, harness_err = {}, {"deletion_auc": 0.0, "insertion_auc": 0.0, "aopc": 0.0, "curves": 0.0,
                                    "pointing": 0}
    unique_curve_sets = 0
    for n, (rec, item) in enumerate(zip(records, frozen), start=1):
        iid = rec["image_id"]
        model_input = prepare_model_input(load_rgb(str(item["path"])), processor)
        blurred = box_blur(model_input, blur_kernel)
        scorer.set_reference(model_input)
        score = float(scorer(model_input[None])[0, 0])
        blurred_score = float(scorer(blurred[None])[0, 0])
        base_scores[iid] = (score, blurred_score)
        cache: dict[tuple, dict] = {}
        for key in K_KEYS + ["shap"]:
            order = orders[(iid, key)]
            if tuple(order) not in cache:
                cache[tuple(order)] = {
                    "deletion": batched(deletion_images(model_input, blurred, order, (7, 7), patch_size)).reshape(-1),
                    "insertion": batched(insertion_images(model_input, blurred, order, (7, 7), patch_size)).reshape(-1)}
                unique_curve_sets += 1
            curves[(iid, key)] = cache[tuple(order)]
        sc = curves[(iid, "shap")]
        ref = shap_metrics[iid]
        a_val, _ = aopc(score, sc["deletion"], fractions)
        harness_err["deletion_auc"] = max(harness_err["deletion_auc"], abs(curve_auc(sc["deletion"]) - float(ref["deletion_auc"])))
        harness_err["insertion_auc"] = max(harness_err["insertion_auc"], abs(curve_auc(sc["insertion"]) - float(ref["insertion_auc"])))
        harness_err["aopc"] = max(harness_err["aopc"], abs(a_val - float(ref["aopc"])))
        harness_err["curves"] = max(harness_err["curves"],
                                    float(np.max(np.abs(sc["deletion"] - np.asarray(shap_curves[iid]["deletion"])))),
                                    float(np.max(np.abs(sc["insertion"] - np.asarray(shap_curves[iid]["insertion"])))))
        crop = [float(v) for v in shap_summary[iid]["crop_box_original"].split(";")]
        visible = [b for b in (clip_box(x["box"], crop) for x in author_boxes[iid]) if b is not None]
        _, _, point = patch_centre(orders[(iid, "shap")][0], (7, 7), patch_size, crop)
        harness_err["pointing"] += int(int(pointing_hit(point, visible, tol_px)) != int(ref["pointing_game_hit"]))
        if n % 50 == 0:
            log(f"[{n}/500] {iid}: curve sets so far {unique_curve_sets}; harness max errors {harness_err}")
    scoring_s = time.perf_counter() - t0
    checks["model_parameters_unchanged"] = params_before == sum(float(p.detach().double().sum()) for p in model.parameters())
    checks["harness_reproduces_shap_curves"] = harness_err["curves"] <= rescore_tol
    checks["harness_reproduces_shap_auc_aopc"] = max(harness_err["deletion_auc"], harness_err["insertion_auc"],
                                                     harness_err["aopc"]) <= rescore_tol
    checks["harness_reproduces_shap_pointing"] = harness_err["pointing"] == 0
    log(f"scored {unique_curve_sets} unique deletion/insertion curve pairs ({scorer.evaluated_images} images) on {device} "
        f"in {scoring_s:.1f}s; harness {harness_err}")

    per_image, curve_rows = [], []
    for rec in records:
        iid = rec["image_id"]
        score, blurred_score = base_scores[iid]
        crop = [float(v) for v in shap_summary[iid]["crop_box_original"].split(";")]
        visible = [b for b in (clip_box(x["box"], crop) for x in author_boxes[iid]) if b is not None]
        checks.setdefault("every_image_has_visible_target_box", True)
        if not visible:
            checks["every_image_has_visible_target_box"] = False
        for key in K_KEYS:
            e = rec["rfem"]["variants"][PRIMARY]["per_k"][key]
            values = np.asarray(e["patch_values"], dtype=np.float64)
            order = orders[(iid, key)]
            c = curves[(iid, key)]
            a_val, drops = aopc(score, c["deletion"], fractions)
            top = order[0]
            (row, col), (cx, cy), point = patch_centre(top, (7, 7), patch_size, crop)
            ks = [fraction_count(f, 49) for f in fractions]
            per_image.append({
                "image_id": iid, "row_index": rec["row_index"], "variant": PRIMARY, "k": key,
                "original_score": score, "fully_blurred_score": blurred_score,
                "deletion_auc": curve_auc(c["deletion"]), "insertion_auc": curve_auc(c["insertion"]), "aopc": a_val,
                **{f"aopc_drop_{fl(f)}": d for f, d in zip(fractions, drops)},
                **{f"patches_removed_{fl(f)}": k for f, k in zip(fractions, ks)},
                "top_patch_index": top, "top_patch_row": row, "top_patch_col": col,
                "top_patch_value": float(values[top]),
                "top_centre_x_model_input": cx, "top_centre_y_model_input": cy,
                "top_centre_x_original_image": point[0], "top_centre_y_original_image": point[1],
                "pointing_target": author_boxes[iid][0]["target"], "pointing_boxes_visible": len(visible),
                "pointing_hit": int(pointing_hit(point, visible, tol_px)),
                "pointing_hit_strict": int(pointing_hit(point, visible, strict_px)),
                "is_empty": int(e["is_empty"]), "ranking_is_meaningful": int(not e["is_empty"]),
                "ranking_equals_index_order": int(order == list(range(49))),
                "top_patch_is_index_fallback": int(values[top] == 0.0),
                "n_nonzero_patches": e["n_nonzero_patches"], "retained_patch_fraction": e["retained_patch_fraction"],
                "n_tied_patches": e["diagnostics"]["n_tied_units"],
                "n_nonzero_tied_patches": e["diagnostics"]["n_nonzero_tied_units"],
                **{f"boundary_tie_{fl(f)}": int(k < 49 and values[order[k - 1]] == values[order[k]])
                   for f, k in zip(fractions, ks)},
                **{f"zero_score_removed_{fl(f)}": int(sum(values[i] == 0.0 for i in order[:k])) for f, k in zip(fractions, ks)},
                "cls_sink_mass_fraction": e["cls_sink_mass_fraction"],
                "prefilter_cls_self_mean": float(np.mean(rec["rfem"]["prefilter_cls_self_per_head"])),
                "prefilter_max_patch_entry": float(max(rec["rfem"]["prefilter_max_patch_entry_per_head"])),
                "generation_runtime_s": rec["runtime"]["total_s"],
            })
            for step in range(50):
                curve_rows.append({"image_id": iid, "k": key, "step": step, "fraction_of_patches": step / 49,
                                   "patch_changed_at_step": "" if step == 0 else order[step - 1],
                                   "patch_rfem_value": "" if step == 0 else float(values[order[step - 1]]),
                                   "deletion_score": float(c["deletion"][step]),
                                   "insertion_score": float(c["insertion"][step])})

    # SHAP reference rows (read-only) and mean curves
    shap_ref = {"deletion_auc": float(np.mean([float(r["deletion_auc"]) for r in shap_metrics.values()])),
                "insertion_auc": float(np.mean([float(r["insertion_auc"]) for r in shap_metrics.values()])),
                "aopc": float(np.mean([float(r["aopc"]) for r in shap_metrics.values()])),
                "pointing_hit": float(np.mean([int(r["pointing_game_hit"]) for r in shap_metrics.values()])),
                "pointing_hit_strict": float(np.mean([int(r["pointing_game_hit_no_tolerance"]) for r in shap_metrics.values()]))}
    summary = []
    for key in K_KEYS:
        sub = [r for r in per_image if r["k"] == key]
        nonempty = [r for r in sub if not r["is_empty"]]
        entry = {"variant": PRIMARY, "k": float(key), "images": len(sub), "failures": len(progress["failures"])}
        for col in METRICS:
            entry[col] = float(np.mean([r[col] for r in sub]))
            entry[f"{col}_nonempty"] = float(np.mean([r[col] for r in nonempty])) if nonempty else float("nan")
            entry[f"{col}_median"] = float(np.median([r[col] for r in sub]))
        entry.update({
            "pointing_hits": int(sum(r["pointing_hit"] for r in sub)),
            "pointing_hits_strict": int(sum(r["pointing_hit_strict"] for r in sub)),
            **{f"aopc_drop_{fl(f)}": float(np.mean([r[f"aopc_drop_{fl(f)}"] for r in sub])) for f in fractions},
            "empty_map_rate": float(np.mean([r["is_empty"] for r in sub])), "empty_maps": len(sub) - len(nonempty),
            "nonempty_maps": len(nonempty),
            "retained_patch_fraction_mean": float(np.mean([r["retained_patch_fraction"] for r in sub])),
            "retained_patch_fraction_median": float(np.median([r["retained_patch_fraction"] for r in sub])),
            "nonzero_patches_mean": float(np.mean([r["n_nonzero_patches"] for r in sub])),
            "ranking_equals_index_order_rate": float(np.mean([r["ranking_equals_index_order"] for r in sub])),
            "top_patch_is_index_fallback_rate": float(np.mean([r["top_patch_is_index_fallback"] for r in sub])),
            "tied_ranking_rate": float(np.mean([any(r[f"boundary_tie_{fl(f)}"] for f in fractions) for r in sub])),
            "nonzero_tie_rate": float(np.mean([r["n_nonzero_tied_patches"] > 0 for r in sub])),
            "zero_score_removed_fraction_mean": float(np.mean([sum(r[f"zero_score_removed_{fl(f)}"] for f in fractions)
                                                               / sum(r[f"patches_removed_{fl(f)}"] for f in fractions) for r in sub])),
            "cls_sink_mass_mean": float(np.mean([r["cls_sink_mass_fraction"] for r in sub])),
            "prefilter_cls_self_mean": float(np.mean([r["prefilter_cls_self_mean"] for r in sub])),
            "generation_runtime_s_mean": float(np.mean([r["generation_runtime_s"] for r in sub])),
        })
        summary.append(entry)
    shap_aopc_drops = {fl(f): float(np.mean([float(r[f"aopc_drop_{fl(f)}"]) for r in shap_metrics.values()]))
                       for f in fractions}

    checks["per_image_rows_500_x_4"] = len(per_image) == 2000
    checks["curve_rows_complete"] = len(curve_rows) == 2000 * 50
    checks["metrics_finite"] = all(np.isfinite([r[c] for r in per_image for c in ("deletion_auc", "insertion_auc", "aopc")]))
    checks["curve_endpoints_consistent"] = all(
        abs(curves[(r["image_id"], r["k"])]["deletion"][0] - r["original_score"]) <= rescore_tol
        and abs(curves[(r["image_id"], r["k"])]["deletion"][-1] - r["fully_blurred_score"]) <= rescore_tol
        and abs(curves[(r["image_id"], r["k"])]["insertion"][-1] - r["original_score"]) <= rescore_tol for r in per_image)
    patch_rows = list(csv.DictReader((EXP / "outputs" / "values" / "full" / "patch_level.csv").open(encoding="utf-8")))
    checks["patch_rows_24500_per_k"] = all(sum(r["k"] == k for r in patch_rows) == 24500 for k in K_KEYS)
    checks["source_shap_folders_unchanged"] = (file_hashes(SOURCE_ROOT), file_hashes(METRICS_ROOT)) == hashes_before
    gate = all(checks.values())
    result = {"gate_passed": gate, "checks": checks, "completed_utc": utc_now(), "runtime_s": time.perf_counter() - started,
              "scoring": {"device": str(device), "unique_curve_pairs": unique_curve_sets,
                          "model_evaluations": scorer.evaluated_images, "scoring_runtime_s": scoring_s,
                          "batch_size": int(source_config["batch_size"])},
              "harness_max_errors": harness_err, "rescore_tolerance": rescore_tol,
              "pointing_tolerance_px": tol_px, "strict_tolerance_px": strict_px, "boxes": box_info,
              "fractions": fractions, "blur_kernel": blur_kernel, "settings_signature": settings["signature"],
              "shap_reference": shap_ref, "shap_reference_aopc_drops": shap_aopc_drops,
              "reused_code_sha256": {n: sha256_file(METRICS_SRC / n) for n in ("vision_metrics.py", "pointing_geometry.py",
                                                                             "run_vision_metrics.py")}
              | {n: sha256_file(SOURCE_ROOT / "src" / n) for n in ("model_wrapper.py", "patch_aggregation.py",
                                                                  "evaluate_faithfulness.py", "run_shap.py")},
              "versions": run_shap.package_versions()}
    write_json(out_dir / "metric_checks.json", result)
    if not gate:
        raise RuntimeError(f"gate failed: {[k for k, v in checks.items() if not v]}")
    write_csv(out_dir / "per_image_metrics.csv", per_image)
    write_csv(out_dir / "summary_by_k.csv", summary)
    write_csv(out_dir / "curve_points.csv", curve_rows)

    def fmt(v):
        return "NA" if v != v else f"{v:.4f}"
    header = ["Metric", "SHAP (reference)"] + [f"RFEM K={k}" for k in K_KEYS]
    md = ["# CLIP Vision RFEM (literal_trdp1): five metrics by K", "",
          "500 frozen COCO val2017 images; simple means over images. SHAP column = completed patch-SHAP evaluation "
          "(read-only reference). No best K is selected.", "",
          "**Empty maps:** where a map is empty, its ranking is the stable patch-index fallback (0, 1, 2, ...) and its "
          "pointing location is patch 0 — not RFEM evidence (empty-map rate below).", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    table_rows = []
    for col, (label, direction) in METRICS.items():
        arrow = "↓" if direction == "lower" else "↑"
        vals = [shap_ref[col]] + [s[col] for s in summary]
        extra = ""
        if col.startswith("pointing"):
            hits = [s["pointing_hits" if col == "pointing_hit" else "pointing_hits_strict"] for s in summary]
            shap_hits = int(round(shap_ref[col] * 500))
            md.append(f"| {label} {arrow} | {fmt(vals[0])} ({shap_hits}/500) | "
                      + " | ".join(f"{fmt(v)} ({h}/500)" for v, h in zip(vals[1:], hits)) + " |")
        else:
            md.append(f"| {label} {arrow} | " + " | ".join(fmt(v) for v in vals) + " |")
        table_rows.append({"metric": col, "direction": direction, "shap_reference": shap_ref[col],
                           **{f"rfem_k{s['k']}": s[col] for s in summary}})
    for col, label in (("empty_map_rate", "Empty-map rate"), ("retained_patch_fraction_mean", "Mean retained-patch fraction"),
                       ("ranking_equals_index_order_rate", "Ranking = patch-index fallback"),
                       ("cls_sink_mass_mean", "CLS-self share of CLS row (after filter)")):
        md.append(f"| {label} | — | " + " | ".join(fmt(s[col]) for s in summary) + " |")
        table_rows.append({"metric": col, "direction": "diagnostic", "shap_reference": "",
                           **{f"rfem_k{s['k']}": s[col] for s in summary}})
    (out_dir / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_csv(out_dir / "summary_table.csv", table_rows)
    tex = ["% generated by clip_vision_rfem_500/src/evaluate_metrics.py", "\\begin{tabular}{lrrrrr}", "\\hline",
           " & ".join(header).replace("K=", "$K$=") + " \\\\", "\\hline"]
    for col, (label, direction) in METRICS.items():
        arrow = "$\\downarrow$" if direction == "lower" else "$\\uparrow$"
        label_tex = label.replace(" px", "\\,px")
        tex.append(label_tex + " " + arrow + " & "
                   + " & ".join(fmt(v) for v in [shap_ref[col]] + [s[col] for s in summary]) + " \\\\")
    tex += ["\\hline", "Empty-map rate & -- & " + " & ".join(fmt(s["empty_map_rate"]) for s in summary) + " \\\\",
            "\\hline", "\\end{tabular}", ""]
    (out_dir / "summary_table.tex").write_text("\n".join(tex), encoding="utf-8")
    for s in summary:
        log(f"K={s['k']:.1f} DAUC={s['deletion_auc']:.4f} IAUC={s['insertion_auc']:.4f} AOPC={s['aopc']:.4f} "
            f"point15={s['pointing_hit']:.4f} ({s['pointing_hits']}/500) strict={s['pointing_hit_strict']:.4f} "
            f"empty={s['empty_map_rate']:.3f} index_order={s['ranking_equals_index_order_rate']:.3f}")
    log(f"SHAP reference {shap_ref}")
    log(f"all {len(checks)} checks passed")
    (EXP / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    (EXP / "outputs" / "logs" / f"evaluate_metrics_{out_dir.name}.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
