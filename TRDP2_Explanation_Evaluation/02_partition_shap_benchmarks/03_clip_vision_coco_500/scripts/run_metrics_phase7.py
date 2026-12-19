"""Phase 7: the five CLIP Vision explanation metrics for all 500 images of run clip_vision_coco_500.

Run with the rfem interpreter. Steps:
  1. preconditions + "before" hashes (dataset, 500 image files, approved boxes, SHAP outputs, SHAP source,
     reference folders, code);
  2. clip_vision_shap_500_metrics/src/run_vision_metrics.py with the final config (writes outputs/);
  3. independent verification of every mandatory check, read back from the written files;
  4. pytest for both projects (the post-run output tests now run);
  5. "after" hashes, and reports/phase7_metrics/{metrics_verification_report.md, metrics_verification.json,
     phase7_run.log}.
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
WORKSPACE = EXPERIMENT.parent
SHAP = EXPERIMENT / "clip_vision_shap_500"
METRICS = EXPERIMENT / "clip_vision_shap_500_metrics"
RUN = "clip_vision_coco_500"
VALUES, EVALUATION, PLOTS = (SHAP / "outputs" / kind / RUN for kind in ("values", "evaluation", "plots"))
OUT = METRICS / "outputs"
REPORT = EXPERIMENT / "reports" / "phase7_metrics"
LOG = REPORT / "phase7_run.log"
RFEM = Path(r"__RFEM_PYTHON__")
FROZEN = {"images_csv": ("clip_vision_shap_500/data/images.csv", "114e2d9cf13b8ec3b418d357b2193779c5ed968443e6fc4f8fff8c874c916c19"),
          "dataset_manifest": ("dataset_manifest.csv", "9b4e8268a7bcf0346f56bdbfdb620d476995e322a07bb158bba5cb1f1771fdf0"),
          "approved_boxes": ("clip_vision_shap_500_metrics/annotations/pointing_game_boxes.csv",
                             "a5725be18b5f145ef1afc1c665a182363c89cbb7b636223a318ca65d8dd80067")}
REFERENCE_AGGREGATES = {"clip_vision_shap": ("e210ea4f7e500c58cd952cd98f3d4b9c63b85d1d811ae84682d5ae295f468c85", 129),
                        "clip_vision_shap_faithfulness_metrics": ("c0a6071ded802e8c34a4b316ff5b451e16f3a96bd9b258e25e4c99d5e15aa088", 37)}
FIVE_ROWS = ["Deletion AUC ↓", "Insertion AUC ↑", "AOPC ↑", "Pointing/Localization Accuracy, 15 px ↑", "Pointing Accuracy, strict 0 px ↑"]
FRACTIONS = {0.1: 5, 0.2: 10, 0.3: 15, 0.5: 25}
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLBACKEND": "Agg",
       "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1"}
CHECKS: list[dict] = []


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(text: str) -> None:
    print(text, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")


def check(name: str, passed: bool, value=None, limit=None, group: str = "") -> bool:
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    CHECKS.append({"group": group, "check": name, "passed": bool(passed), "value": value, "limit": limit})
    log(f"  [{'PASS' if passed else 'FAIL'}] {group} | {name}" + (f" | value={value}" if value is not None else "")
        + (f" limit={limit}" if limit is not None else ""))
    return bool(passed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate(folder: Path) -> tuple[str, int]:
    files = sorted((p for p in folder.rglob("*") if p.is_file()), key=lambda p: p.relative_to(WORKSPACE).as_posix().encode())
    listing = "".join(f"{sha256(p)} *{p.relative_to(WORKSPACE).as_posix()}\n" for p in files)
    return hashlib.sha256(listing.encode()).hexdigest(), len(files)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def snapshot() -> dict:
    snap = {key: sha256(EXPERIMENT / rel) for key, (rel, _) in FROZEN.items()}
    snap["image_files"] = aggregate(SHAP / "data" / "images")
    snap["shap_values"] = aggregate(VALUES)
    snap["shap_evaluation"] = aggregate(EVALUATION)
    snap["shap_plots"] = aggregate(PLOTS)
    snap["shap_source"] = aggregate(SHAP / "src")
    snap["shap_config"] = sha256(SHAP / "config.json")
    snap["metrics_source"] = aggregate(METRICS / "src")
    snap["smoke"] = aggregate(EXPERIMENT / "smoke")
    for name in REFERENCE_AGGREGATES:
        snap[f"reference {name}"] = aggregate(WORKSPACE / name)
    return snap


def run(label: str, args: list[str], cwd: Path) -> tuple[int, str]:
    log(f"\n$ ({label}) {sys.executable} {' '.join(args)}   [cwd={cwd}]   {now()}")
    start = time.perf_counter()
    proc = subprocess.run([sys.executable, *args], cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = (proc.stdout or "") + (proc.stderr or "")
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(output + ("" if output.endswith("\n") else "\n"))
    log(f"-> exit code {proc.returncode} in {time.perf_counter() - start:.0f} s")
    return proc.returncode, output


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log(f"\n######## Phase 7 session {now()}")
    log(f"sys.executable: {sys.executable} (Python {platform.python_version()})")

    # ---------------------------------------------------------------- 1. preconditions
    log("\n== 1. Preconditions")
    check("sys.executable is the rfem interpreter", Path(sys.executable).resolve() == RFEM.resolve(), sys.executable, str(RFEM), "environment")
    status = (EXPERIMENT / "PHASE_STATUS.md").read_text(encoding="utf-8")
    check("Phases 1-6 checked in PHASE_STATUS.md", all(re.search(rf"^- \[x\] \*\*Phase {i}:", status, re.M) for i in range(1, 7)), group="precondition")
    p6 = json.loads((EXPERIMENT / "reports" / f"full_shap_{RUN}" / "full_shap_checks.json").read_text(encoding="utf-8"))
    failed = read_csv(EXPERIMENT / "reports" / f"full_shap_{RUN}" / "failed_images.csv")
    check("Phase 6 validation passed with 0 failed images", p6["passed"] and p6["counts"]["failed_images"] == 0 and not failed,
          f"{p6['counts']['passed']}/{p6['counts']['checks']}, failed {len(failed)}", "all, 0", "precondition")
    summaries = read_csv(VALUES / "image_summary.csv")
    check("SHAP run has exactly 500 unique images", len(summaries) == 500 and len({r["image_id"] for r in summaries}) == 500, len(summaries), 500, "precondition")
    for key, (rel, expected) in FROZEN.items():
        got = sha256(EXPERIMENT / rel)
        check(f"{key} SHA-256 unchanged", got == expected, got[:16], expected[:16], "precondition")
    for name, (agg, count) in REFERENCE_AGGREGATES.items():
        got = aggregate(WORKSPACE / name)
        check(f"reference {name} unchanged", got == (agg, count), f"{got[0][:16]}... ({got[1]})", f"{agg[:16]}... ({count})", "precondition")
    code_lines = (EXPERIMENT / "logs" / "phase7_code_hashes.sha256").read_text(encoding="utf-8").splitlines()
    changed = [l.split(" *", 1)[1] for l in code_lines if sha256(EXPERIMENT / l.split(" *", 1)[1]) != l.split(" *", 1)[0]]
    check("code matches the Phase 7 freeze (logs/phase7_code_hashes.sha256)", not changed, changed or f"{len(code_lines)} files", "unchanged", "precondition")
    existing = [p for p in OUT.rglob("*") if p.is_file()]
    check("metrics outputs folder empty before the run", not existing, len(existing), 0, "precondition")
    if not all(c["passed"] for c in CHECKS):
        log("Precondition failed; not computing metrics.")
        return finish(started, None)
    before = snapshot()
    log("before-hashes: " + json.dumps({k: (v if isinstance(v, str) else f"{v[0][:16]}... ({v[1]} files)") for k, v in before.items()}))

    # ---------------------------------------------------------------- 2. metrics
    log("\n== 2. Five metrics (run_vision_metrics.py, final config)")
    code, _ = run("metrics", ["src/run_vision_metrics.py"], METRICS)
    check("run_vision_metrics.py exit code 0 (all metric gates passed)", code == 0, code, 0, "metrics")
    if code != 0:
        return finish(started, None)

    # ---------------------------------------------------------------- 3. verification
    log("\n== 3. Independent verification of the written outputs")
    sys.path.insert(0, str(METRICS / "src"))
    from pointing_geometry import patch_centre  # noqa: E402
    from vision_metrics import clip_box, curve_auc, pointing_hit, rank_patches  # noqa: E402

    checks_json = json.loads((OUT / "checks.json").read_text(encoding="utf-8"))
    per_image = read_csv(OUT / "per_image_metrics.csv")
    points = read_csv(OUT / "curve_points.csv")
    table = read_csv(OUT / "summary_table.csv")
    ids = [r["image_id"] for r in read_csv(SHAP / "data" / "images.csv")]
    stored = {r["image_id"]: r for r in summaries}
    patch_rows: dict[str, list[dict[str, str]]] = {}
    for r in read_csv(VALUES / "patch_shap_values.csv"):
        patch_rows.setdefault(r["image_id"], []).append(r)
    faith = {(r["image_id"], float(r["fraction"])): r for r in read_csv(EVALUATION / "faithfulness.csv")}
    boxes = read_csv(EXPERIMENT / FROZEN["approved_boxes"][0])

    check("checks.json gate passed", checks_json["gate_passed"], f"{sum(checks_json['checks'].values())}/{len(checks_json['checks'])}", "all", "metrics")
    check("per_image_metrics.csv: exactly 500 rows in frozen order", [r["image_id"] for r in per_image] == ids, len(per_image), 500, "outputs")
    check("curve_points.csv: exactly 25,000 rows", len(points) == 25_000, len(points), 25_000, "outputs")
    check("summary_table.csv: exactly the five rows", [r["Metric"] for r in table] == FIVE_ROWS, [r["Metric"] for r in table], FIVE_ROWS, "outputs")
    for name in ("summary_table.md", "summary_table.tex", "run.log", "checks.json"):
        check(f"{name} written", (OUT / name).exists() and (OUT / name).stat().st_size > 100, group="outputs")
    curve_pages = sorted((OUT / "plots" / "per_image_curves").glob("*.png"))
    pointing_pages = sorted((OUT / "plots" / "pointing_game").glob("*.png"))
    check("paginated deletion/insertion curves: 20 pages (PNG + PDF)", len(curve_pages) == 20 and all(p.with_suffix(".pdf").exists() for p in curve_pages),
          len(curve_pages), 20, "outputs")
    check("paginated pointing-game panels: 20 pages (PNG + PDF)", len(pointing_pages) == 20 and all(p.with_suffix(".pdf").exists() for p in pointing_pages),
          len(pointing_pages), 20, "outputs")
    check("mean deletion/insertion curve plot (PNG + PDF)", all((OUT / "plots" / f"deletion_insertion_curves_mean{s}").exists() for s in (".png", ".pdf")),
          group="outputs")

    by_points: dict[str, list[dict[str, str]]] = {}
    for p in points:
        by_points.setdefault(p["image_id"], []).append(p)
    err = {"rank": [], "abs_rank": [], "del_start": [], "del_end": [], "ins_start": [], "ins_end": [], "comp": [], "suff": [], "aopc": [],
           "auc": [], "pointing": [], "steps": []}
    hits15 = hits0 = evaluated = 0
    with np.load(VALUES / "shap_arrays.npz") as arrays:
        for row in per_image:
            i = row["image_id"]
            grid = np.asarray(arrays[f"{i}_patch_shap"], dtype=np.float64)
            order = rank_patches(grid)
            brute = sorted(range(49), key=lambda j: (-abs(grid.reshape(-1)[j]), j))
            pts = by_points[i]
            curve_order = [int(p["patch_changed_at_step"]) for p in pts[1:]]
            err["rank"].append(order == brute == curve_order)
            abs_rank = {int(r["patch_index"]): int(r["abs_rank"]) for r in patch_rows[i]}
            err["abs_rank"].append([abs_rank[j] for j in order] == list(range(1, 50)))
            err["steps"].append([int(p["step"]) for p in pts] == list(range(50)))
            d = np.array([float(p["deletion_score"]) for p in pts])
            n = np.array([float(p["insertion_score"]) for p in pts])
            s = stored[i]
            score, blurred = float(s["score"]), float(s["fully_blurred_score"])
            err["del_start"].append(abs(d[0] - score))
            err["del_end"].append(abs(d[-1] - blurred))
            err["ins_start"].append(abs(n[0] - blurred))
            err["ins_end"].append(abs(n[-1] - score))
            for f, k in FRACTIONS.items():
                fr = faith[(i, f)]
                assert [int(x) for x in fr["selected_patches"].split()] == order[:k], (i, f)  # verified: selections coincide
                err["comp"].append(abs(d[k] - float(fr["comprehensiveness_score"])))
                err["suff"].append(abs(n[k] - float(fr["sufficiency_score"])))
            original = float(row["original_score"])
            drops = [original - d[k] for k in FRACTIONS.values()]
            err["aopc"].append(abs(float(np.mean(drops)) - float(row["aopc"])))
            err["aopc"].append(max(abs(drops[j] - float(row[f"aopc_drop_f{int(f * 100):02d}"])) for j, f in enumerate(FRACTIONS)))
            err["auc"].append(max(abs(curve_auc(d) - float(row["deletion_auc"])), abs(curve_auc(n) - float(row["insertion_auc"]))))
            crop = [float(v) for v in s["crop_box_original"].split(";")]
            _, _, point = patch_centre(order[0], (7, 7), 32, crop)
            visible = [b for b in (clip_box(tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")), crop) for r in boxes if r["image_id"] == i) if b is not None]
            h15, h0 = int(pointing_hit(point, visible, 15.0)), int(pointing_hit(point, visible, 0.0))
            recorded = (row["pointing_game_hit"], row["pointing_game_hit_no_tolerance"])
            err["pointing"].append(recorded == (str(h15), str(h0)) and bool(visible)
                                   and point == (float(row["max_shap_centre_x_original_image"]), float(row["max_shap_centre_y_original_image"])))
            evaluated += recorded[0] in ("0", "1") and recorded[1] in ("0", "1")
            hits15 += h15
            hits0 += h0

    g = "mandatory"
    check("ranking by descending |SHAP|, ties by patch index (= brute force = curve order) for every image", all(err["rank"]), sum(err["rank"]), 500, g)
    check("reconstructed ranking equals stored abs_rank for every image", all(err["abs_rank"]), sum(err["abs_rank"]), 500, g)
    check("every image has deletion and insertion states k = 0..49", all(err["steps"]), sum(err["steps"]), 500, g)
    for key, label in (("del_start", "deletion D_0 = stored original score"), ("del_end", "deletion D_49 = stored fully blurred score"),
                       ("ins_start", "insertion I_0 = stored fully blurred score"), ("ins_end", "insertion I_49 = stored original score")):
        check(f"{label} (all 500, <= 1e-5)", max(err[key]) <= 1e-5, f"max {max(err[key]):.2e}", 1e-5, g)
    check("deletion at k = 5, 10, 15, 25 = stored comprehensiveness scores (all 2,000, <= 1e-5)", max(err["comp"]) <= 1e-5 and len(err["comp"]) == 2000,
          f"max {max(err['comp']):.2e} over {len(err['comp'])}", 1e-5, g)
    check("insertion at k = 5, 10, 15, 25 = stored sufficiency scores (all 2,000, <= 1e-5)", max(err["suff"]) <= 1e-5 and len(err["suff"]) == 2000,
          f"max {max(err['suff']):.2e} over {len(err['suff'])}", 1e-5, g)
    check("recomputed AOPC = mean of the four deletion drops (and each drop) for every image", max(err["aopc"]) <= 1e-12, f"max {max(err['aopc']):.1e}", 1e-12, g)
    check("DAUC / IAUC = trapezoidal area over k/49 recomputed from the curve points", max(err["auc"]) <= 1e-12, f"max {max(err['auc']):.1e}", 1e-12, g)
    check("every annotation row approved (1,181 rows, 500 images)", {r["status"] for r in boxes} == {"approved"} and len({r["image_id"] for r in boxes}) == 500,
          len(boxes), "all approved", g)
    check("every image contributes to both pointing accuracies (500 evaluated, visible box, hits recompute)",
          evaluated == 500 and all(err["pointing"]), f"{evaluated} evaluated, {sum(err['pointing'])} recomputed", 500, g)
    check("model parameter checksum unchanged; model in eval mode",
          checks_json["checks"]["model_parameters_unchanged"] and checks_json["checks"]["model_in_eval_mode"], group=g)
    check("cross-check against stored faithfulness applied to all 500 images at all four fractions",
          checks_json["summary"]["images_faithfulness_crosschecked_all_fractions"] == 500,
          checks_json["summary"]["images_faithfulness_crosschecked_all_fractions"], 500, g)

    values = {r["Metric"]: float(r["CLIP Vision"]) for r in table}
    means = {"Deletion AUC ↓": float(np.mean([float(r["deletion_auc"]) for r in per_image])),
             "Insertion AUC ↑": float(np.mean([float(r["insertion_auc"]) for r in per_image])),
             "AOPC ↑": float(np.mean([float(r["aopc"]) for r in per_image])),
             FIVE_ROWS[3]: hits15 / 500, FIVE_ROWS[4]: hits0 / 500}
    check("summary = simple means over 500 images and hits/500 (no CIs or tests in the table)",
          all(abs(values[k] - means[k]) <= 1e-12 for k in FIVE_ROWS), {k: round(v, 6) for k, v in values.items()}, "means, hits/500", "aggregation")
    md = (OUT / "summary_table.md").read_text(encoding="utf-8")
    check("markdown table shows hit counts out of 500", f"({hits15}/500)" in md and f"({hits0}/500)" in md, f"{hits15}/500, {hits0}/500", group="aggregation")

    # ---------------------------------------------------------------- 4. tests
    log("\n== 4. Tests (pytest, rfem)")
    tests = {}
    for label, project in (("clip_vision_shap_500", SHAP), ("clip_vision_shap_500_metrics", METRICS)):
        code, output = run(f"pytest {label}", ["-m", "pytest", "tests", "-p", "no:cacheprovider", "-q", "-rs"], project)
        summary = next((line.strip("= ") for line in reversed(output.splitlines()) if re.search(r"\d+ passed", line)), "no summary")
        tests[label] = summary
        check(f"pytest {label}", code == 0 and "failed" not in summary and "error" not in summary and "skipped" not in summary,
              summary, "exit 0, nothing failed or skipped", "tests")

    # ---------------------------------------------------------------- 5. integrity
    log("\n== 5. Integrity (before vs after)")
    after = snapshot()
    for key in before:
        b, a = before[key], after[key]
        check(f"{key} unchanged", a == b, a if isinstance(a, str) else f"{a[0][:16]}... ({a[1]} files)", "unchanged", "integrity")
    caches = [p for base in (EXPERIMENT, WORKSPACE / "clip_vision_shap", WORKSPACE / "clip_vision_shap_faithfulness_metrics")
              for p in base.rglob("*") if p.name in ("__pycache__", ".pytest_cache")]
    check("no __pycache__ / .pytest_cache written", not caches, len(caches), 0, "integrity")
    return finish(started, {"values": values, "hits15": hits15, "hits0": hits0, "tests": tests, "checks_json": checks_json, "before": before})


def finish(started: float, ctx: dict | None) -> int:
    passed = ctx is not None and all(c["passed"] for c in CHECKS)
    payload = {"phase": 7, "run_name": RUN, "completed_utc": now(), "passed": passed, "interpreter": sys.executable,
               "runtime_seconds": round(time.perf_counter() - started, 1),
               "counts": {"checks": len(CHECKS), "passed": sum(c["passed"] for c in CHECKS)}, "checks": CHECKS}
    if ctx:
        payload.update({"summary_table": ctx["values"], "pointing_hits": {"15px": ctx["hits15"], "strict_0px": ctx["hits0"], "images": 500},
                        "tests": ctx["tests"], "metrics_gate_checks": ctx["checks_json"]["checks"],
                        "hashes_before_and_after": {k: (v if isinstance(v, str) else list(v)) for k, v in ctx["before"].items()}})
    (REPORT / "metrics_verification.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Phase 7 metrics verification: clip_vision_coco_500", "",
             f"- Completed: {payload['completed_utc']} (UTC); interpreter `{payload['interpreter']}`",
             f"- Result: **{'PASS' if passed else 'FAIL'}** ({payload['counts']['passed']}/{payload['counts']['checks']} checks)",
             f"- Metric outputs: `{OUT}`", ""]
    if ctx:
        v = ctx["values"]
        lines += ["## Final table (500 COCO val2017 images)", "", "| Metric | CLIP Vision |", "|---|---:|",
                  f"| Deletion AUC ↓ | {v[FIVE_ROWS[0]]:.4f} |", f"| Insertion AUC ↑ | {v[FIVE_ROWS[1]]:.4f} |", f"| AOPC ↑ | {v[FIVE_ROWS[2]]:.4f} |",
                  f"| Pointing/Localization Accuracy, 15 px ↑ | {v[FIVE_ROWS[3]]:.4f} ({ctx['hits15']}/500) |",
                  f"| Pointing Accuracy, strict 0 px ↑ | {v[FIVE_ROWS[4]]:.4f} ({ctx['hits0']}/500) |", "",
                  "Simple unweighted means over 500 images; pointing = hits / 500. No confidence intervals or tests.", "",
                  "Tests: " + "; ".join(f"{k}: {s}" for k, s in ctx["tests"].items()), ""]
    lines += ["## All checks", "", "| Group | Check | Result | Value | Limit |", "|---|---|:---:|---|---|"]
    for c in CHECKS:
        value = str(c["value"]).replace("|", "/") if c["value"] is not None else ""
        lines.append(f"| {c['group']} | {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {value[:180]} | {c['limit'] if c['limit'] is not None else ''} |")
    (REPORT / "metrics_verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nPHASE 7 {'PASSED' if passed else 'FAILED'}: {payload['counts']['passed']}/{payload['counts']['checks']} checks. "
        f"Report: {REPORT / 'metrics_verification_report.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
