"""Phase 5 smoke test: the real final pipeline on the first two frozen images (run smoke_exact_2).

Everything runs in the rfem interpreter that runs this script. Steps:
  1. preconditions (phase checklist, approved + frozen boxes, frozen image list, final outputs empty);
  2. every unit and integration test of both projects (pytest);
  3. SHAP with the final settings (500 evaluations, batch 32, blur 128, patch 32, seed 42, CUDA if
     available, faithfulness + stability + figures) on the first two images, into smoke/smoke_exact_2/;
  4. resume check: the same run interrupted after one image (partial run) and resumed;
  5. the five metrics on the smoke run, into smoke/smoke_exact_2/metrics_outputs/;
  6. independent per-image checks read back from the written files, plot render checks, integrity checks;
  7. smoke_checks.json, smoke_test_report.md and smoke_run.log.
Nothing is written into clip_vision_shap_500/outputs or clip_vision_shap_500_metrics/outputs.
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
from PIL import Image

EXPERIMENT = Path(__file__).resolve().parents[1]
WORKSPACE = EXPERIMENT.parent
SHAP_PROJECT = EXPERIMENT / "clip_vision_shap_500"
METRICS_PROJECT = EXPERIMENT / "clip_vision_shap_500_metrics"
RUN = "smoke_exact_2"
RESUME_RUN = "smoke_exact_2_resume"
SMOKE = EXPERIMENT / "smoke" / RUN
SHAP_OUT = SMOKE / "shap_outputs"
METRICS_OUT = SMOKE / "metrics_outputs"
LOG = SMOKE / "smoke_run.log"
FROZEN_IMAGES_CSV = "114e2d9cf13b8ec3b418d357b2193779c5ed968443e6fc4f8fff8c874c916c19"
FROZEN_BOXES = "a5725be18b5f145ef1afc1c665a182363c89cbb7b636223a318ca65d8dd80067"
REFERENCE_AGGREGATES = {"clip_vision_shap": ("e210ea4f7e500c58cd952cd98f3d4b9c63b85d1d811ae84682d5ae295f468c85", 129),
                        "clip_vision_shap_faithfulness_metrics": ("c0a6071ded802e8c34a4b316ff5b451e16f3a96bd9b258e25e4c99d5e15aa088", 37)}
FINAL_SETTINGS = {"model_name": "openai/clip-vit-base-patch32", "max_evals": 500, "batch_size": 32, "blur_kernel": 128,
                  "patch_size": 32, "seed": 42, "faithfulness_fractions": [0.1, 0.2, 0.3, 0.5], "random_repeats": 10}
TIME_FIELDS = {"runtime_seconds", "rerun_runtime_seconds"}
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1"}

CHECKS: list[dict] = []


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(text: str) -> None:
    print(text, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")


def check(name: str, passed: bool, value=None, limit=None, image: str = "all", group: str = "") -> bool:
    CHECKS.append({"group": group, "image": image, "check": name, "passed": bool(passed),
                   "value": value if not isinstance(value, (np.floating, np.integer)) else value.item(), "limit": limit})
    log(f"  [{'PASS' if passed else 'FAIL'}] {group} | {image} | {name}" + (f" | value={value}" if value is not None else "")
        + (f" limit={limit}" if limit is not None else ""))
    return bool(passed)


def run(label: str, args: list[str], cwd: Path) -> tuple[int, str]:
    log(f"\n$ ({label}) {sys.executable} {' '.join(args)}   [cwd={cwd}]")
    start = time.perf_counter()
    proc = subprocess.run([sys.executable, *args], cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = (proc.stdout or "") + (proc.stderr or "")
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(output + ("\n" if not output.endswith("\n") else ""))
    log(f"-> exit code {proc.returncode} in {time.perf_counter() - start:.1f}s")
    return proc.returncode, output


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def folder_aggregate(folder: Path) -> tuple[str, int]:
    """Same as `find <dir> -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum` run from the workspace."""
    files = sorted((p for p in folder.rglob("*") if p.is_file()), key=lambda p: p.relative_to(WORKSPACE).as_posix().encode())
    listing = "".join(f"{sha256(p)} *{p.relative_to(WORKSPACE).as_posix()}\n" for p in files)
    return hashlib.sha256(listing.encode()).hexdigest(), len(files)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def strip_time(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{k: v for k, v in r.items() if k not in TIME_FIELDS} for r in rows]


def png_ok(path: Path) -> tuple[bool, str]:
    try:
        with Image.open(path) as handle:
            handle.load()
            arr = np.asarray(handle.convert("RGB"), dtype=np.float32)
        ok = arr.shape[0] > 100 and arr.shape[1] > 100 and float(arr.std()) > 1.0
        return ok, f"{arr.shape[1]}x{arr.shape[0]} px, std {arr.std():.1f}"
    except Exception as error:  # noqa: BLE001
        return False, f"{type(error).__name__}: {error}"


def pdf_ok(path: Path) -> tuple[bool, str]:
    data = path.read_bytes()
    ok = data.startswith(b"%PDF") and b"%%EOF" in data[-1024:] and len(data) > 2_000
    return ok, f"{len(data):,} bytes"


def final_outputs_files() -> int:
    return sum(1 for folder in (SHAP_PROJECT / "outputs", METRICS_PROJECT / "outputs") for p in folder.rglob("*") if p.is_file())


def main() -> int:
    if SMOKE.exists() and any(SMOKE.iterdir()):
        raise SystemExit(f"{SMOKE} already exists; refusing to overwrite a previous smoke test.")
    SMOKE.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    started = time.perf_counter()
    log(f"Phase 5 smoke test {RUN} started {now()}")
    log(f"interpreter: {sys.executable} (Python {platform.python_version()})")

    # ---------------------------------------------------------------- 1. preconditions
    log("\n== 1. Preconditions")
    status = (EXPERIMENT / "PHASE_STATUS.md").read_text(encoding="utf-8")
    for phase in (1, 2, 3, 4):
        check(f"Phase {phase} checked in PHASE_STATUS.md", re.search(rf"^- \[x\] \*\*Phase {phase}:", status, re.M) is not None, group="precondition")
    boxes_csv = METRICS_PROJECT / "annotations" / "pointing_game_boxes.csv"
    boxes = read_csv(boxes_csv)
    check("all box rows approved", {r["status"] for r in boxes} == {"approved"}, f"{len(boxes)} rows", "approved only", group="precondition")
    check("boxes cover all 500 images", len({r["image_id"] for r in boxes}) == 500, len({r["image_id"] for r in boxes}), 500, group="precondition")
    check("boxes CSV equals frozen SHA-256", sha256(boxes_csv) == FROZEN_BOXES, sha256(boxes_csv)[:16], FROZEN_BOXES[:16], group="precondition")
    images_csv = SHAP_PROJECT / "data" / "images.csv"
    check("images.csv equals frozen SHA-256", sha256(images_csv) == FROZEN_IMAGES_CSV, sha256(images_csv)[:16], FROZEN_IMAGES_CSV[:16], group="precondition")
    check("final output folders empty before the smoke test", final_outputs_files() == 0, final_outputs_files(), 0, group="precondition")
    images = read_csv(images_csv)[:2]
    manifest = {r["image_id"]: r for r in read_csv(EXPERIMENT / "dataset_manifest.csv") if r["selected"] == "1"}
    smoke_ids = [r["image_id"] for r in images]
    check("smoke images = manifest selection ranks 1 and 2",
          [int(manifest[i]["selection_rank"]) for i in smoke_ids] == [1, 2], ", ".join(smoke_ids), "ranks 1, 2", group="precondition")
    before = {"images_csv": sha256(images_csv), "boxes": sha256(boxes_csv),
              **{f"image {r['image_id']}": sha256(SHAP_PROJECT / r["image_path"]) for r in images}}
    for r in images:
        check("image file matches frozen SHA-256", before[f"image {r['image_id']}"] == r["sha256"], before[f"image {r['image_id']}"][:16],
              r["sha256"][:16], image=r["image_id"], group="precondition")
    if not all(c["passed"] for c in CHECKS):
        log("Precondition failed; stopping.")
        return finish(started, aborted=True)

    # ---------------------------------------------------------------- 2. tests
    log("\n== 2. Unit and integration tests (pytest, rfem)")
    tests = {}
    for label, project in (("clip_vision_shap_500", SHAP_PROJECT), ("clip_vision_shap_500_metrics", METRICS_PROJECT)):
        code, output = run(f"pytest {label}", ["-m", "pytest", "tests", "-p", "no:cacheprovider", "-q", "-rs"], project)
        summary = next((line.strip("= ") for line in reversed(output.splitlines()) if re.search(r"\d+ passed", line)), "no summary")
        tests[label] = summary
        check(f"pytest {label}", code == 0 and "failed" not in summary and "error" not in summary, summary, "exit 0, no failures", group="tests")

    # ---------------------------------------------------------------- 3. SHAP smoke run (final settings)
    log("\n== 3. SHAP smoke run with the final settings")
    shap_args = ["src/run_shap.py", "--max-images", "2", "--output-root", str(SHAP_OUT)]
    code, _ = run("SHAP smoke", [*shap_args, "--run-name", RUN], SHAP_PROJECT)
    check("SHAP smoke run exit code 0 (all SHAP gates passed)", code == 0, code, 0, group="shap")
    values, plots, evaluation = (SHAP_OUT / kind / RUN for kind in ("values", "plots", "evaluation"))

    # ---------------------------------------------------------------- 4. resume check
    log("\n== 4. Resume check: interrupted after image 1, then resumed")
    code_partial, _ = run("SHAP partial (1 image)", [*shap_args[:1], "--max-images", "1", "--output-root", str(SHAP_OUT), "--run-name", RESUME_RUN], SHAP_PROJECT)
    code_resume, out_resume = run("SHAP resume (2 images)", [*shap_args, "--run-name", RESUME_RUN, "--resume"], SHAP_PROJECT)
    check("partial run and resume exit code 0", code_partial == 0 and code_resume == 0, f"{code_partial}, {code_resume}", "0, 0", group="resume")

    # ---------------------------------------------------------------- 5. metrics
    log("\n== 5. Five metrics on the smoke run")
    code, _ = run("metrics", ["src/run_vision_metrics.py", "--source-outputs-root", str(SHAP_OUT), "--source-run-name", RUN,
                              "--output-dir", str(METRICS_OUT), "--expected-image-count", "2"], METRICS_PROJECT)
    check("metrics run exit code 0 (all metric gates passed)", code == 0, code, 0, group="metrics")

    # ---------------------------------------------------------------- 6. independent checks
    log("\n== 6. Checks read back from the written files")
    sys.path.insert(0, str(METRICS_PROJECT / "src"))
    from pointing_geometry import patch_centre  # noqa: E402
    from vision_metrics import clip_box, curve_auc, fraction_count, pointing_hit, rank_patches  # noqa: E402

    stored_config = json.loads((values / "config.json").read_text(encoding="utf-8"))
    gates = json.loads((evaluation / "gates.json").read_text(encoding="utf-8"))
    summaries = {r["image_id"]: r for r in read_csv(values / "image_summary.csv")}
    patch_rows = read_csv(values / "patch_shap_values.csv")
    faith = read_csv(evaluation / "faithfulness.csv")
    stability = read_csv(evaluation / "stability.csv") if (evaluation / "stability.csv").exists() else []
    mchecks = json.loads((METRICS_OUT / "checks.json").read_text(encoding="utf-8"))
    per_image = {r["image_id"]: r for r in read_csv(METRICS_OUT / "per_image_metrics.csv")}
    curve_points = read_csv(METRICS_OUT / "curve_points.csv")
    table = read_csv(METRICS_OUT / "summary_table.csv")

    for key, expected in FINAL_SETTINGS.items():
        check(f"setting {key} = final value", stored_config[key] == expected, stored_config[key], expected, group="settings")
    check("device resolved to CUDA (available)", stored_config["device_resolved"].startswith("cuda"), stored_config["device_resolved"], "cuda", group="settings")
    check("figures, faithfulness and stability enabled", not (stored_config["no_figures"] or stored_config["no_faithfulness"] or stored_config["no_stability"]),
          f"figures={not stored_config['no_figures']}, faithfulness={not stored_config['no_faithfulness']}, stability={not stored_config['no_stability']}",
          "all enabled", group="settings")
    check("SHAP run gates.json passed", gates["passed"], f"{sum(g['passed'] for g in gates['checks'])}/{len(gates['checks'])}", "all", group="shap")
    check("metrics checks.json gate passed", mchecks["gate_passed"], f"{sum(mchecks['checks'].values())}/{len(mchecks['checks'])}", "all", group="metrics")
    model_gates = {g["name"]: g["passed"] for g in gates["checks"] if g["name"].startswith("model")}
    check("SHAP run: model in eval mode and parameter checksum unchanged", model_gates == {"model in eval mode (no training)": True,
          "model parameter checksum unchanged": True}, model_gates, "both true", group="model")
    check("metrics run: model in eval mode and parameters unchanged",
          mchecks["checks"]["model_in_eval_mode"] and mchecks["checks"]["model_parameters_unchanged"],
          f"eval={mchecks['checks']['model_in_eval_mode']}, unchanged={mchecks['checks']['model_parameters_unchanged']}", "both true", group="model")
    check("faithfulness rows: 4 fractions x 2 images", len(faith) == 8, len(faith), 8, group="shap")
    check("stability re-run (1,000 evaluations) on the stability image", [r["image_id"] for r in stability] == ["COCO_000000177489"]
          and all(int(r["rerun_model_evaluations"]) == 1000 for r in stability), [(r["image_id"], r["rerun_model_evaluations"]) for r in stability],
          "COCO_000000177489, 1000", group="shap")

    with np.load(values / "shap_arrays.npz") as arrays:
        for image_id in smoke_ids:
            s, m = summaries[image_id], per_image[image_id]
            grid = np.asarray(arrays[f"{image_id}_patch_shap"], dtype=np.float64)
            base = float(arrays[f"{image_id}_base_value"])
            score, blurred = float(s["score"]), float(s["fully_blurred_score"])
            g = "per-image"
            check("SHAP evaluations = 500 (full budget)", int(s["shap_model_evaluations"]) == 500, s["shap_model_evaluations"], 500, image_id, g)
            check("full-image score is 1", abs(score - 1.0) <= 1e-5, f"{abs(score - 1.0):.2e}", 1e-5, image_id, g)
            check("base value equals fully blurred score", abs(base - blurred) <= 1e-5 and abs(base - float(s["base_value"])) == 0,
                  f"{abs(base - blurred):.2e}", 1e-5, image_id, g)
            residual = abs(score - (base + grid.sum()))
            check("additivity residual (stored and recomputed from patches)", abs(float(s["additivity_residual"])) <= 1e-6 and residual <= 1e-6,
                  f"stored {float(s['additivity_residual']):.2e}, recomputed {residual:.2e}", 1e-6, image_id, g)
            check("patch-conservation error", abs(float(s["patch_conservation_error"])) <= 1e-9, f"{float(s['patch_conservation_error']):.2e}", 1e-9, image_id, g)
            rows = [r for r in patch_rows if r["image_id"] == image_id]
            check("exactly 49 finite patch values", grid.shape == (7, 7) and np.all(np.isfinite(grid)) and len(rows) == 49 and int(m["patches"]) == 49,
                  f"grid {grid.shape}, csv rows {len(rows)}", 49, image_id, g)
            points = [p for p in curve_points if p["image_id"] == image_id]
            order = [int(p["patch_changed_at_step"]) for p in points[1:]]
            abs_order = [int(i) for i in np.argsort(-np.abs(grid.reshape(-1)), kind="stable")]
            negatives = int((grid < 0).sum())
            check("ranking uses |SHAP| (stable, ties by index)", order == abs_order == rank_patches(grid)
                  and [float(p["patch_abs_shap"]) for p in points[1:]] == sorted((float(p["patch_abs_shap"]) for p in points[1:]), reverse=True),
                  f"{negatives} negative patch values; top patch {order[0]}", "order = argsort(-|SHAP|)", image_id, g)
            deletion = np.array([float(p["deletion_score"]) for p in points])
            insertion = np.array([float(p["insertion_score"]) for p in points])
            original = float(m["original_score"])
            check("deletion has 50 points", len(deletion) == 50 and [int(p["step"]) for p in points] == list(range(50)), len(deletion), 50, image_id, g)
            check("insertion has 50 points", len(insertion) == 50, len(insertion), 50, image_id, g)
            check("original score rescored = stored SHAP score", abs(original - score) <= 1e-5, f"{abs(original - score):.2e}", 1e-5, image_id, g)
            check("deletion begins at the original score", abs(deletion[0] - original) <= 1e-5, f"{abs(deletion[0] - original):.2e}", 1e-5, image_id, g)
            check("deletion ends at the fully blurred score", abs(deletion[-1] - blurred) <= 1e-5, f"{abs(deletion[-1] - blurred):.2e}", 1e-5, image_id, g)
            check("insertion begins at the fully blurred score", abs(insertion[0] - blurred) <= 1e-5, f"{abs(insertion[0] - blurred):.2e}", 1e-5, image_id, g)
            check("insertion ends at the original score", abs(insertion[-1] - original) <= 1e-5, f"{abs(insertion[-1] - original):.2e}", 1e-5, image_id, g)
            check("DAUC / IAUC recompute from the 50 points", abs(curve_auc(deletion) - float(m["deletion_auc"])) <= 1e-12
                  and abs(curve_auc(insertion) - float(m["insertion_auc"])) <= 1e-12,
                  f"DAUC {float(m['deletion_auc']):.4f}, IAUC {float(m['insertion_auc']):.4f}", "1e-12", image_id, g)
            ks = [int(m[f"patches_removed_f{p}"]) for p in ("10", "20", "30", "50")]
            aopc = float(np.mean([original - deletion[k] for k in ks]))
            check("AOPC uses k = 5, 10, 15, 25", ks == [5, 10, 15, 25] == [fraction_count(f, 49) for f in (0.1, 0.2, 0.3, 0.5)]
                  and abs(aopc - float(m["aopc"])) <= 1e-12, f"k={ks}, AOPC {float(m['aopc']):.4f}", "[5, 10, 15, 25]", image_id, g)
            crop = [float(v) for v in s["crop_box_original"].split(";")]
            _, _, point = patch_centre(order[0], (7, 7), 32, crop)
            visible = [b for b in (clip_box(tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")), crop) for r in boxes if r["image_id"] == image_id) if b is not None]
            hit15, hit0 = int(pointing_hit(point, visible, 15.0)), int(pointing_hit(point, visible, 0.0))
            check("both localization variants recorded and recompute (15 px, strict 0 px)",
                  m["pointing_game_hit"] in ("0", "1") and m["pointing_game_hit_no_tolerance"] in ("0", "1")
                  and (int(m["pointing_game_hit"]), int(m["pointing_game_hit_no_tolerance"])) == (hit15, hit0)
                  and point == (float(m["max_shap_centre_x_original_image"]), float(m["max_shap_centre_y_original_image"])),
                  f"15 px hit={m['pointing_game_hit']}, 0 px hit={m['pointing_game_hit_no_tolerance']}, target '{m['pointing_game_target']}'",
                  "recorded + recomputed", image_id, g)

    names = [r["Metric"] for r in table]
    check("summary table has the five metric rows", names == ["Deletion AUC ↓", "Insertion AUC ↑", "AOPC ↑",
          "Pointing/Localization Accuracy, 15 px ↑", "Pointing Accuracy, strict 0 px ↑"], names, "5 rows", group="metrics")

    # plots
    expected_plots = []
    for image_id in smoke_ids:
        for stem in ("original_and_input", "SHAP_patch_overlay", "SHAP_patch_overlay_values", "SHAP_pixel_map", "SHAP_patch_bar"):
            expected_plots.append(plots / image_id / f"{image_id}_{stem}")
    expected_plots += [plots / "mean_absolute_patch_shap", plots / "overview" / "all_images_patch_shap_overview_page_01",
                       evaluation / "faithfulness_curves", METRICS_OUT / "plots" / "deletion_insertion_curves_mean",
                       METRICS_OUT / "plots" / "per_image_curves" / "deletion_insertion_curves_page_01",
                       METRICS_OUT / "plots" / "pointing_game" / "pointing_game_page_01"]
    plot_details = []
    for stem in expected_plots:
        png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
        png_good, png_info = png_ok(png) if png.exists() else (False, "missing")
        pdf_good, pdf_info = pdf_ok(pdf) if pdf.exists() else (False, "missing")
        plot_details.append({"figure": str(stem.relative_to(SMOKE)), "png": png_info, "pdf": pdf_info, "ok": png_good and pdf_good})
    bad = [d["figure"] for d in plot_details if not d["ok"]]
    check("all plots render (PNG decodes, non-blank; PDF well-formed)", not bad, f"{len(plot_details) - len(bad)}/{len(plot_details)} figures x PNG+PDF",
          "all", group="plots")

    # resume equivalence
    rv, re_eval = SHAP_OUT / "values" / RESUME_RUN, SHAP_OUT / "evaluation" / RESUME_RUN
    resume_config = json.loads((rv / "config.json").read_text(encoding="utf-8"))
    same_csv = {name: strip_time(read_csv(a / name)) == strip_time(read_csv(b / name))
                for a, b, name in ((values, rv, "image_summary.csv"), (values, rv, "patch_shap_values.csv"),
                                   (evaluation, re_eval, "faithfulness.csv"), (evaluation, re_eval, "stability.csv"))}
    max_diff, identical = 0.0, True
    with np.load(values / "shap_arrays.npz") as a, np.load(rv / "shap_arrays.npz") as b:
        same_keys = sorted(a.files) == sorted(b.files)
        for key in a.files:
            diff = float(np.max(np.abs(np.asarray(a[key], dtype=np.float64) - np.asarray(b[key], dtype=np.float64))))
            max_diff = max(max_diff, diff)
            identical &= bool(np.array_equal(a[key], b[key]))
    resumed = resume_config.get("images_resumed_from_checkpoint")
    check("resume loaded image 1 from its checkpoint", resumed == 1, resumed, 1, group="resume")
    check("resume reproduces the same outputs (CSV values and all arrays identical)", all(same_csv.values()) and same_keys and identical,
          f"CSV identical {same_csv}; arrays bit-identical={identical}, max |diff| {max_diff:.1e}", "identical", group="resume")
    resume_gates = json.loads((re_eval / "gates.json").read_text(encoding="utf-8"))
    check("resumed run gates passed", resume_gates["passed"], f"{sum(g['passed'] for g in resume_gates['checks'])}/{len(resume_gates['checks'])}", "all", group="resume")

    # integrity
    log("\n== 7. Integrity after the smoke test")
    after = {"images_csv": sha256(images_csv), "boxes": sha256(boxes_csv),
             **{f"image {r['image_id']}": sha256(SHAP_PROJECT / r["image_path"]) for r in images}}
    check("smoke images, image list and boxes unchanged", after == before, "unchanged" if after == before else after, "unchanged", group="integrity")
    check("final output folders still empty (smoke kept separate)", final_outputs_files() == 0, final_outputs_files(), 0, group="integrity")
    for name, (aggregate, count) in REFERENCE_AGGREGATES.items():
        got, n = folder_aggregate(WORKSPACE / name)
        check(f"reference {name} unchanged", (got, n) == (aggregate, count), f"{got[:16]}… ({n} files)", f"{aggregate[:16]}… ({count})", group="integrity")
    caches = [str(p) for base in (EXPERIMENT, WORKSPACE / "clip_vision_shap", WORKSPACE / "clip_vision_shap_faithfulness_metrics")
              for p in base.rglob("*") if p.name in ("__pycache__", ".pytest_cache")]
    check("no __pycache__ / .pytest_cache written", not caches, len(caches), 0, group="integrity")

    return finish(started, tests=tests, metrics_table=table, per_image=per_image, summaries=summaries, plot_details=plot_details,
                  stored_config=stored_config, gates=gates, mchecks=mchecks, max_diff=max_diff, identical=identical, smoke_ids=smoke_ids)


def finish(started: float, aborted: bool = False, **ctx) -> int:
    passed = bool(CHECKS) and all(c["passed"] for c in CHECKS) and not aborted
    result = {"run_name": RUN, "completed_utc": now(), "passed": passed, "aborted": aborted, "interpreter": sys.executable,
              "runtime_seconds": round(time.perf_counter() - started, 1), "smoke_root": str(SMOKE),
              "counts": {"checks": len(CHECKS), "passed": sum(c["passed"] for c in CHECKS)}, "checks": CHECKS}
    if not aborted:
        result.update({"tests": ctx["tests"], "plots": ctx["plot_details"],
                       "summary_table_smoke_2_images": {r["Metric"]: float(r["CLIP Vision"]) for r in ctx["metrics_table"]}})
    (SMOKE / "smoke_checks.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(result, aborted, ctx)
    log(f"\nSMOKE TEST {'PASSED' if passed else 'FAILED'}: {result['counts']['passed']}/{result['counts']['checks']} checks "
        f"in {result['runtime_seconds']} s. Report: {SMOKE / 'smoke_test_report.md'}")
    return 0 if passed else 1


def write_report(result: dict, aborted: bool, ctx: dict) -> None:
    lines = [f"# Smoke test report: {RUN}", "",
             f"- Completed: {result['completed_utc']} (UTC), runtime {result['runtime_seconds']} s",
             f"- Interpreter: `{result['interpreter']}`",
             f"- Result: **{'PASS' if result['passed'] else 'FAIL'}** ({result['counts']['passed']}/{result['counts']['checks']} checks)",
             f"- Outputs (separate from the final run): `{SMOKE}`", ""]
    if not aborted:
        cfg, per_image, summaries = ctx["stored_config"], ctx["per_image"], ctx["summaries"]
        lines += ["## Set-up", "",
                  f"- Images: the first two of the frozen selection: {', '.join(ctx['smoke_ids'])} (manifest ranks 1 and 2)",
                  f"- Final settings: `{cfg['model_name']}` on `{cfg['device_resolved']}`, Partition SHAP, max_evals {cfg['max_evals']}, "
                  f"batch {cfg['batch_size']}, blur {cfg['blur_kernel']}, patch {cfg['patch_size']}, seed {cfg['seed']}, "
                  f"faithfulness {cfg['faithfulness_fractions']} × {cfg['random_repeats']} random repeats, stability image "
                  f"{', '.join(cfg['stability_image_ids_resolved'])} at {cfg['stability_max_evals']} evaluations, figures on (PNG + PDF, 200 dpi)",
                  "- Metrics: Deletion AUC, Insertion AUC, AOPC, Pointing/Localization Accuracy (15 px), strict Pointing Accuracy (0 px)",
                  "- Tests: " + "; ".join(f"{k}: {v}" for k, v in ctx["tests"].items()), "",
                  "## Per-image values (smoke only, not results)", "",
                  "| Image | Base (= fully blurred) | Sum SHAP | Residual | Conservation | Negative patches | DAUC | IAUC | AOPC | Target | Hit 15 px | Hit 0 px |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|:---:|"]
        for image_id in ctx["smoke_ids"]:
            s, m = summaries[image_id], per_image[image_id]
            negatives = next(c["value"] for c in result["checks"] if c["image"] == image_id and c["check"].startswith("ranking"))
            lines.append(f"| {image_id} | {float(s['base_value']):.4f} | {float(s['sum_shap_values']):+.4f} | {float(s['additivity_residual']):.1e} "
                         f"| {float(s['patch_conservation_error']):.1e} | {negatives.split(' negative')[0]} | {float(m['deletion_auc']):.4f} "
                         f"| {float(m['insertion_auc']):.4f} | {float(m['aopc']):.4f} | {m['pointing_game_target']} "
                         f"| {m['pointing_game_hit']} | {m['pointing_game_hit_no_tolerance']} |")
        lines += ["", "Two images exercise the pipeline; these numbers are not experiment results and are not merged into the final results.", "",
                  "## Smoke summary table (2 images)", "", "| Metric | Smoke (2 images) |", "|---|---:|",
                  *[f"| {r['Metric']} | {float(r['CLIP Vision']):.4f} |" for r in ctx["metrics_table"]], "",
                  "## Resume", "",
                  f"Run `{RESUME_RUN}` was stopped after image 1 (a partial run with `--max-images 1`) and continued with `--resume`, "
                  f"which reloaded image 1 from its checkpoint and computed image 2. Compared with the uninterrupted `{RUN}`: "
                  f"arrays bit-identical = {ctx['identical']}, max |difference| {ctx['max_diff']:.1e}; CSVs identical apart from wall-clock "
                  "columns. A genuine mid-run crash is covered by `tests/test_resume.py`.", "",
                  "## Plots", "", "| Figure | PNG | PDF |", "|---|---|---|",
                  *[f"| `{d['figure']}` | {d['png']} | {d['pdf']} |" for d in ctx["plot_details"]], ""]
    lines += ["## All checks", "", "| Group | Image | Check | Result | Value | Limit |", "|---|---|---|:---:|---|---|"]
    for c in result["checks"]:
        value = str(c["value"]).replace("|", "/") if c["value"] is not None else ""
        lines.append(f"| {c['group']} | {c['image']} | {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {value} | {c['limit'] if c['limit'] is not None else ''} |")
    lines += ["", "Validation checks confirm the pipeline; they are not result metrics.", ""]
    (SMOKE / "smoke_test_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
