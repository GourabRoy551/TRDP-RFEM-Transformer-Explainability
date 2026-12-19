"""Phase 6: the full 500-image CLIP Vision Partition SHAP run (clip_vision_coco_500) with validation.

Run with the rfem interpreter. Steps:
  1. preconditions (Phases 1-5, frozen images / manifest / boxes, smoke test, reference folders, code hashes);
  2. clip_vision_shap_500/src/run_shap.py --run-name clip_vision_coco_500 (adds --resume automatically when
     the run already has checkpoints; completed images are reloaded, never recomputed or overwritten);
  3. validation read back from the written files (counts, uniqueness, 49 patches, additivity, conservation,
     base = fully blurred, model eval mode + checksum, figures, hashes, reference folders);
  4. reports/full_shap_clip_vision_coco_500/: full_shap_run_report.md, full_shap_checks.json,
     full_shap_run.log (appended across resumes), failed_images.csv (header only when complete).
The five-metric table is not computed here. Exit code 0 only if every check passes.

Usage (rfem interpreter):
  run_full_shap.py --validate-only   preconditions + validation + reports for a run you started yourself
                                     (src/run_shap.py --run-name clip_vision_coco_500 [--resume], with tqdm bar)
  run_full_shap.py --run             preconditions, then run (or resume) SHAP here, then validation + reports
"""

from __future__ import annotations

import argparse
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
SHAP = EXPERIMENT / "clip_vision_shap_500"
RUN = "clip_vision_coco_500"
VALUES, PLOTS, EVALUATION = (SHAP / "outputs" / kind / RUN for kind in ("values", "plots", "evaluation"))
REPORT_DIR = EXPERIMENT / "reports" / f"full_shap_{RUN}"
LOG = REPORT_DIR / "full_shap_run.log"
RFEM = Path(r"__RFEM_PYTHON__")
FROZEN = {
    "images_csv": ("clip_vision_shap_500/data/images.csv", "114e2d9cf13b8ec3b418d357b2193779c5ed968443e6fc4f8fff8c874c916c19"),
    "dataset_manifest": ("dataset_manifest.csv", "9b4e8268a7bcf0346f56bdbfdb620d476995e322a07bb158bba5cb1f1771fdf0"),
    "approved_boxes": ("clip_vision_shap_500_metrics/annotations/pointing_game_boxes.csv",
                       "a5725be18b5f145ef1afc1c665a182363c89cbb7b636223a318ca65d8dd80067"),
}
REFERENCE_AGGREGATES = {"clip_vision_shap": ("e210ea4f7e500c58cd952cd98f3d4b9c63b85d1d811ae84682d5ae295f468c85", 129),
                        "clip_vision_shap_faithfulness_metrics": ("c0a6071ded802e8c34a4b316ff5b451e16f3a96bd9b258e25e4c99d5e15aa088", 37)}
FINAL = {"model_name": "openai/clip-vit-base-patch32", "device": "auto", "max_evals": 500, "batch_size": 32, "blur_kernel": 128,
         "patch_size": 32, "seed": 42, "faithfulness_fractions": [0.1, 0.2, 0.3, 0.5], "random_repeats": 10,
         "local_files_only": True, "no_faithfulness": False, "no_stability": False, "no_figures": False, "skip_hash_check": False}
PER_IMAGE_FIGURES = ("original_and_input", "SHAP_patch_overlay", "SHAP_patch_overlay_values", "SHAP_pixel_map", "SHAP_patch_bar")
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLBACKEND": "Agg",
       "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1"}
CHECKS: list[dict] = []
FAILED: dict[str, list[str]] = {}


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


def fail_image(image_id: str, reason: str) -> None:
    FAILED.setdefault(image_id, []).append(reason)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def folder_aggregate(folder: Path) -> tuple[str, int]:
    files = sorted((p for p in folder.rglob("*") if p.is_file()), key=lambda p: p.relative_to(WORKSPACE).as_posix().encode())
    listing = "".join(f"{sha256(p)} *{p.relative_to(WORKSPACE).as_posix()}\n" for p in files)
    return hashlib.sha256(listing.encode()).hexdigest(), len(files)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def preconditions() -> dict:
    log("\n== 1. Preconditions")
    same_interpreter = Path(sys.executable).resolve() == RFEM.resolve()
    check("sys.executable is the rfem interpreter", same_interpreter, sys.executable, str(RFEM), "environment")
    status = (EXPERIMENT / "PHASE_STATUS.md").read_text(encoding="utf-8")
    for phase in (1, 2, 3, 4, 5):
        check(f"Phase {phase} checked in PHASE_STATUS.md", re.search(rf"^- \[x\] \*\*Phase {phase}:", status, re.M) is not None, group="precondition")
    hashes = {}
    for key, (relative, expected) in FROZEN.items():
        hashes[key] = sha256(EXPERIMENT / relative)
        check(f"{key} SHA-256 unchanged", hashes[key] == expected, hashes[key][:16], expected[:16], "precondition")
    images = read_csv(SHAP / "data" / "images.csv")
    check("500 frozen images, unique IDs", len(images) == 500 and len({r["image_id"] for r in images}) == 500, len(images), 500, "precondition")
    boxes = read_csv(EXPERIMENT / FROZEN["approved_boxes"][0])
    check("annotation CSV fully approved", {r["status"] for r in boxes} == {"approved"} and len({r["image_id"] for r in boxes}) == 500,
          f"{len(boxes)} rows", "all approved, 500 images", "precondition")
    smoke = json.loads((EXPERIMENT / "smoke" / "smoke_exact_2" / "smoke_checks.json").read_text(encoding="utf-8"))
    check("smoke test passed", smoke["passed"] is True, f"{smoke['counts']['passed']}/{smoke['counts']['checks']}", "all", "precondition")
    for name, (aggregate, count) in REFERENCE_AGGREGATES.items():
        got, n = folder_aggregate(WORKSPACE / name)
        check(f"reference {name} unchanged", (got, n) == (aggregate, count), f"{got[:16]}... ({n})", f"{aggregate[:16]}... ({count})", "precondition")
    code_lines = (EXPERIMENT / "logs" / "phase6_code_hashes.sha256").read_text(encoding="utf-8").splitlines()
    changed = [line.split(" *", 1)[1] for line in code_lines if sha256(EXPERIMENT / line.split(" *", 1)[1]) != line.split(" *", 1)[0]]
    check("code unchanged since the Phase 6 freeze (logs/phase6_code_hashes.sha256)", not changed, changed or f"{len(code_lines)} files",
          "unchanged", "precondition")
    smoke_before = folder_aggregate(EXPERIMENT / "smoke")
    image_hashes = {r["image_id"]: r["sha256"] for r in images}
    return {"images": images, "hashes": hashes, "smoke_before": smoke_before, "image_hashes": image_hashes}


def run_shap() -> int:
    resume = (VALUES / "per_image").exists() and any((VALUES / "per_image").glob("*.json"))
    args = [sys.executable, "src/run_shap.py", "--run-name", RUN, *(["--resume"] if resume else [])]
    log(f"\n== 2. SHAP run{' (resume)' if resume else ''}: {' '.join(args)}   [cwd={SHAP}]   {now()}")
    start = time.perf_counter()
    with subprocess.Popen(args, cwd=SHAP, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            with LOG.open("a", encoding="utf-8") as stream:
                stream.write(line)
            if re.match(r"\s+\[(\d+)/500\]", line) and (int(re.match(r"\s+\[(\d+)/", line).group(1)) % 25 == 0):
                print(line.rstrip(), flush=True)
        code = proc.wait()
    log(f"-> run_shap exit code {code} after {time.perf_counter() - start:.0f} s ({now()})")
    return code


def validate(pre: dict, shap_exit: int) -> dict:
    log("\n== 3. Validation from the written files")
    images = pre["images"]
    ids = [r["image_id"] for r in images]
    if shap_exit is None:
        log("  (SHAP was run manually; its success is judged from gates.json and the completeness checks below)")
    else:
        check("run_shap exit code 0 (all SHAP gates passed)", shap_exit == 0, shap_exit, 0, "run")
    config = json.loads((VALUES / "config.json").read_text(encoding="utf-8"))
    gates = json.loads((EVALUATION / "gates.json").read_text(encoding="utf-8"))
    for key, expected in FINAL.items():
        check(f"setting {key}", config.get(key) == expected, config.get(key), expected, "settings")
    check("device resolved to CUDA", str(config["device_resolved"]).startswith("cuda"), config["device_resolved"], "cuda", "settings")
    check("run executed by the rfem interpreter", Path(config["python_executable"]).resolve() == RFEM.resolve(), config["python_executable"], str(RFEM), "settings")
    check("stability image = first frozen image at 1,000 evaluations",
          config["stability_image_ids_resolved"] == [ids[0]] and config["stability_max_evals"] == 1000,
          f"{config['stability_image_ids_resolved']} @ {config['stability_max_evals']}", f"[{ids[0]}] @ 1000", "settings")
    check("package versions saved", all(k in config["versions"] for k in ("python", "torch", "transformers", "shap", "numpy", "scipy", "matplotlib", "pillow")),
          config["versions"], "all", "settings")
    check("explained output is image-only cosine self-similarity (no text encoder / prompts)",
          config["explained_output"].startswith("cosine(CLIP image embedding of masked image"), config["explained_output"], "image-only", "settings")
    check("SHAP gates.json passed", gates["passed"], f"{sum(g['passed'] for g in gates['checks'])}/{len(gates['checks'])}", "all", "run")
    gate = {g["name"]: g for g in gates["checks"]}
    check("model remained in eval mode", gate["model in eval mode (no training)"]["passed"], gate["model in eval mode (no training)"]["value"], True, "model")
    check("model parameter checksum unchanged", gate["model parameter checksum unchanged"]["passed"],
          gate["model parameter checksum unchanged"]["value"], gate["model parameter checksum unchanged"]["limit"], "model")

    summaries = read_csv(VALUES / "image_summary.csv")
    patches = read_csv(VALUES / "patch_shap_values.csv")
    faith = read_csv(EVALUATION / "faithfulness.csv")
    stability = read_csv(EVALUATION / "stability.csv")
    summary_ids = [r["image_id"] for r in summaries]
    check("image_summary.csv: 500 rows", len(summaries) == 500, len(summaries), 500, "counts")
    check("500 unique images completed, in frozen order, none duplicated", summary_ids == ids and len(set(summary_ids)) == 500,
          f"{len(set(summary_ids))} unique; order matches={summary_ids == ids}", "frozen order", "counts")
    check("patch_shap_values.csv: 24,500 rows", len(patches) == 24_500, len(patches), 24_500, "counts")
    check("faithfulness.csv: 2,000 rows (4 per image)", len(faith) == 2_000, len(faith), 2_000, "counts")
    check("stability.csv: 1 row", len(stability) == 1 and stability[0]["image_id"] == ids[0], len(stability), 1, "counts")
    for image_id in set(ids) - set(summary_ids):
        fail_image(image_id, "not completed")

    by_image_patches: dict[str, list[dict[str, str]]] = {}
    for row in patches:
        by_image_patches.setdefault(row["image_id"], []).append(row)
    by_image_faith: dict[str, list[float]] = {}
    for row in faith:
        by_image_faith.setdefault(row["image_id"], []).append(float(row["fraction"]))
    checkpoints = sorted(p.name for p in (VALUES / "per_image").iterdir())
    check("checkpoints: one .json + one .npz per image, no temporary files",
          checkpoints == sorted([f"{i}.json" for i in ids] + [f"{i}.npz" for i in ids]), len(checkpoints), 1000, "counts")

    stats = {"additivity": [], "recomputed_additivity": [], "conservation": [], "base_vs_blurred": [], "score_vs_1": [], "evaluations": [],
             "runtime": [], "negative_patches": 0, "images_with_negative": 0, "base": [], "sum_shap": []}
    per_image_log = []
    summary_by_id = {r["image_id"]: r for r in summaries}
    with np.load(VALUES / "shap_arrays.npz") as arrays:
        keys = set(arrays.files)
        check("arrays: pixel, patch and base value for all 500 images",
              all({f"{i}_pixel_shap", f"{i}_patch_shap", f"{i}_base_value"} <= keys for i in ids), len(keys), "1,500 + stability", "counts")
        for image_id in ids:
            s = summary_by_id.get(image_id)
            if s is None:
                continue
            try:
                grid = np.asarray(arrays[f"{image_id}_patch_shap"], dtype=np.float64)
                pixels = np.asarray(arrays[f"{image_id}_pixel_shap"])
                base = float(arrays[f"{image_id}_base_value"])
            except KeyError:
                fail_image(image_id, "missing arrays")
                continue
            score, blurred = float(s["score"]), float(s["fully_blurred_score"])
            rows = sorted(by_image_patches.get(image_id, []), key=lambda r: int(r["patch_index"]))
            additivity, recomputed = abs(float(s["additivity_residual"])), abs(score - (base + grid.sum()))
            conservation = abs(float(s["patch_conservation_error"]))
            base_gap = abs(base - blurred)
            evaluations = int(s["shap_model_evaluations"])
            if grid.shape != (7, 7) or pixels.shape != (224, 224) or not np.all(np.isfinite(grid)) or not np.all(np.isfinite(pixels)):
                fail_image(image_id, f"array shape/finite: grid {grid.shape}, pixels {pixels.shape}")
            if len(rows) != 49 or [int(r["patch_index"]) for r in rows] != list(range(49)):
                fail_image(image_id, f"{len(rows)} patch rows")
            elif np.max(np.abs(grid.reshape(-1) - np.array([float(r["shap_value"]) for r in rows]))) != 0.0:
                fail_image(image_id, "npz patch values differ from CSV")
            if sorted(by_image_faith.get(image_id, [])) != [0.1, 0.2, 0.3, 0.5]:
                fail_image(image_id, f"faithfulness fractions {by_image_faith.get(image_id)}")
            if additivity > 1e-6 or recomputed > 1e-6:
                fail_image(image_id, f"additivity {additivity:.2e} / recomputed {recomputed:.2e}")
            if conservation > 1e-9:
                fail_image(image_id, f"conservation {conservation:.2e}")
            if base_gap > 1e-5 or base != float(s["base_value"]):
                fail_image(image_id, f"base vs fully blurred {base_gap:.2e}")
            if abs(score - 1.0) > 1e-5:
                fail_image(image_id, f"score {score}")
            if not 0 < evaluations <= 500:
                fail_image(image_id, f"evaluations {evaluations}")
            if sha256(SHAP / "data" / "images" / f"{image_id.removeprefix('COCO_')}.jpg") != pre["image_hashes"][image_id]:
                fail_image(image_id, "image file hash changed")
            figure_files = [PLOTS / image_id / f"{image_id}_{stem}{ext}" for stem in PER_IMAGE_FIGURES for ext in (".png", ".pdf")]
            if not all(p.exists() and p.stat().st_size > 2_000 for p in figure_files):
                fail_image(image_id, "per-image figure missing or empty")
            stats["additivity"].append(additivity)
            stats["recomputed_additivity"].append(recomputed)
            stats["conservation"].append(conservation)
            stats["base_vs_blurred"].append(base_gap)
            stats["score_vs_1"].append(abs(score - 1.0))
            stats["evaluations"].append(evaluations)
            stats["runtime"].append(float(s["runtime_seconds"]))
            stats["base"].append(base)
            stats["sum_shap"].append(float(s["sum_shap_values"]))
            negatives = int((grid < 0).sum())
            stats["negative_patches"] += negatives
            stats["images_with_negative"] += negatives > 0
            per_image_log.append(f"{image_id}  SHAP runtime {float(s['runtime_seconds']):6.2f} s  model evaluations {evaluations}"
                                 f"  residual {additivity:.1e}  conservation {conservation:.1e}  base-blurred {base_gap:.1e}")
    log("\nPer-image SHAP runtime and model-evaluation count (from image_summary.csv):")
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(per_image_log) + "\n")

    check("exactly 49 patch values per image", not any("patch rows" in r or "shape" in r for v in FAILED.values() for r in v),
          f"{len(by_image_patches)} images", "49 each", "per-image")
    check("every image satisfies additivity (|residual| <= 1e-6, stored and recomputed)",
          max(stats["additivity"] + stats["recomputed_additivity"]) <= 1e-6, f"max {max(stats['additivity'] + stats['recomputed_additivity']):.2e}", 1e-6, "per-image")
    check("every image satisfies patch conservation (<= 1e-9)", max(stats["conservation"]) <= 1e-9, f"max {max(stats['conservation']):.2e}", 1e-9, "per-image")
    check("every base value agrees with the fully blurred score (<= 1e-5)", max(stats["base_vs_blurred"]) <= 1e-5,
          f"max {max(stats['base_vs_blurred']):.2e}", 1e-5, "per-image")
    check("every unmasked image scores 1 (<= 1e-5)", max(stats["score_vs_1"]) <= 1e-5, f"max {max(stats['score_vs_1']):.2e}", 1e-5, "per-image")
    check("SHAP model evaluations within the 500 budget for every image", min(stats["evaluations"]) > 0 and max(stats["evaluations"]) <= 500,
          f"{min(stats['evaluations'])}-{max(stats['evaluations'])}", "1-500", "per-image")
    check("four source-faithfulness rows per image", all(sorted(v) == [0.1, 0.2, 0.3, 0.5] for v in by_image_faith.values()) and len(by_image_faith) == 500,
          len(by_image_faith), 500, "per-image")
    check("all per-image figures present (5 x PNG + PDF per image)", not any("figure" in r for v in FAILED.values() for r in v), 5_000, 5_000, "figures")

    overview = sorted((PLOTS / "overview").glob("*.png"))
    global_pages = sorted(PLOTS.glob("mean_absolute_patch_shap_page_*.png"))
    check("overview gallery paginated: 20 pages of 25 (PNG + PDF)", len(overview) == 20 and all(p.with_suffix(".pdf").exists() for p in overview),
          len(overview), 20, "figures")
    check("global plot paginated: 10 pages of 50 (PNG + PDF)", len(global_pages) == 10 and all(p.with_suffix(".pdf").exists() for p in global_pages),
          len(global_pages), 10, "figures")
    check("faithfulness curves and run report written", (EVALUATION / "faithfulness_curves.png").exists() and (EVALUATION / "run_report.md").exists(),
          group="figures")
    bad_png = []
    for png in [*PLOTS.rglob("*.png"), *EVALUATION.glob("*.png")]:
        try:
            with Image.open(png) as handle:
                handle.verify()
        except Exception:  # noqa: BLE001
            bad_png.append(str(png))
    pdfs = [*PLOTS.rglob("*.pdf"), *EVALUATION.glob("*.pdf")]
    bad_pdf = [str(p) for p in pdfs if not p.read_bytes()[:4] == b"%PDF"]
    check("every PNG verifies and every PDF has a PDF header", not bad_png and not bad_pdf,
          f"{len(list(PLOTS.rglob('*.png'))) + 1} PNG, {len(pdfs)} PDF; bad {len(bad_png) + len(bad_pdf)}", "0 bad", "figures")

    log("\n== 4. Integrity after the run")
    for key, (relative, expected) in FROZEN.items():
        check(f"{key} SHA-256 unchanged after the run", sha256(EXPERIMENT / relative) == expected, group="integrity")
    check("all 500 image files unchanged", not any("image file hash" in r for v in FAILED.values() for r in v), group="integrity")
    for name, (aggregate, count) in REFERENCE_AGGREGATES.items():
        got, n = folder_aggregate(WORKSPACE / name)
        check(f"no file of reference {name} modified", (got, n) == (aggregate, count), f"{got[:16]}... ({n})", f"{aggregate[:16]}... ({count})", "integrity")
    check("smoke outputs untouched (kept separate)", folder_aggregate(EXPERIMENT / "smoke") == pre["smoke_before"], group="integrity")
    metric_outputs = [p for p in (EXPERIMENT / "clip_vision_shap_500_metrics" / "outputs").rglob("*") if p.is_file()]
    check("five-metric table not computed in this phase (metrics outputs empty)", not metric_outputs, len(metric_outputs), 0, "integrity")
    caches = [p for p in EXPERIMENT.rglob("*") if p.name in ("__pycache__", ".pytest_cache")]
    check("no __pycache__ / .pytest_cache written", not caches, len(caches), 0, "integrity")
    check("no failed image", not FAILED, len(FAILED), 0, "per-image")
    return {"config": config, "gates": gates, "stats": stats, "faith": faith, "stability": stability}


def write_outputs(started: float, pre: dict, result: dict | None) -> int:
    passed = bool(CHECKS) and all(c["passed"] for c in CHECKS) and result is not None and not FAILED
    with (REPORT_DIR / "failed_images.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["image_id", "reasons"])
        for image_id, reasons in FAILED.items():
            writer.writerow([image_id, "; ".join(reasons)])
    payload = {"run_name": RUN, "completed_utc": now(), "passed": passed, "interpreter": sys.executable,
               "driver_runtime_seconds": round(time.perf_counter() - started, 1),
               "counts": {"checks": len(CHECKS), "passed": sum(c["passed"] for c in CHECKS), "failed_images": len(FAILED)},
               "checks": CHECKS, "failed_images": FAILED}
    if result:
        st = result["stats"]
        payload["statistics"] = {
            "max_additivity_residual": max(st["additivity"]), "max_recomputed_additivity": max(st["recomputed_additivity"]),
            "max_patch_conservation_error": max(st["conservation"]), "max_base_vs_fully_blurred": max(st["base_vs_blurred"]),
            "max_score_vs_1": max(st["score_vs_1"]), "shap_evaluations_min_max": [min(st["evaluations"]), max(st["evaluations"])],
            "shap_runtime_seconds_total": round(sum(st["runtime"]), 1), "negative_patch_values": st["negative_patches"],
            "images_with_negative_patch_values": st["images_with_negative"],
            "base_value_min_mean_max": [min(st["base"]), float(np.mean(st["base"])), max(st["base"])],
            "total_run_runtime_seconds": result["config"]["total_runtime_seconds"],
            "images_resumed_from_checkpoint_last_session": result["config"]["images_resumed_from_checkpoint"]}
    (REPORT_DIR / "full_shap_checks.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(payload, result)
    log(f"\nFULL SHAP RUN {'PASSED' if passed else 'FAILED'}: {payload['counts']['passed']}/{payload['counts']['checks']} checks, "
        f"{len(FAILED)} failed images. Report: {REPORT_DIR / 'full_shap_run_report.md'}")
    return 0 if passed else 1


def write_report(payload: dict, result: dict | None) -> None:
    lines = [f"# Full SHAP run report: {RUN}", "",
             f"- Completed: {payload['completed_utc']} (UTC)",
             f"- Interpreter: `{payload['interpreter']}`",
             f"- Result: **{'PASS' if payload['passed'] else 'FAIL'}** ({payload['counts']['passed']}/{payload['counts']['checks']} checks; "
             f"failed images: {payload['counts']['failed_images']})",
             f"- Outputs: `{SHAP / 'outputs'}` → `values/{RUN}`, `plots/{RUN}`, `evaluation/{RUN}` (separate from `smoke/`)", ""]
    if result:
        cfg, st = result["config"], payload["statistics"]
        lines += ["## Settings", "",
                  f"`{cfg['model_name']}` (vision tower + projection; image-only cosine self-similarity, no text encoder or prompts) on "
                  f"`{cfg['device_resolved']}`, offline cached model; Partition SHAP, max_evals {cfg['max_evals']}, batch {cfg['batch_size']}, "
                  f"blur {cfg['blur_kernel']}, patch {cfg['patch_size']} (7×7), seed {cfg['seed']}, faithfulness {cfg['faithfulness_fractions']} "
                  f"× {cfg['random_repeats']} random repeats, stability {cfg['stability_image_ids_resolved'][0]} at {cfg['stability_max_evals']} evaluations; "
                  "inference only (eval mode, parameter checksum gate). Exact configuration and package versions: "
                  f"`values/{RUN}/config.json` and `run_settings.json`.", "",
                  "Versions: " + ", ".join(f"{k} {v}" for k, v in cfg["versions"].items()), "",
                  "## Outputs", "",
                  "| File | Count |", "|---|---:|",
                  "| `image_summary.csv` | 500 rows |", "| `patch_shap_values.csv` | 24,500 rows |",
                  "| `faithfulness.csv` | 2,000 rows (4 per image) |", "| `stability.csv` | 1 row |",
                  "| `shap_arrays.npz` | pixel (224×224), patch (7×7) and base value for 500 images + stability grid |",
                  "| `per_image/` checkpoints | 500 × (.json + .npz) |", "| per-image figures | 500 × 5 × (PNG + PDF) |",
                  "| overview gallery | 20 pages × 25 images |", "| global plot | 10 pages × 50 images |", "",
                  "## Numerical checks", "",
                  "| Quantity | Value | Limit |", "|---|---:|---:|",
                  f"| max \\|additivity residual\\| (stored / recomputed from patches) | {st['max_additivity_residual']:.2e} / {st['max_recomputed_additivity']:.2e} | 1e-6 |",
                  f"| max patch-conservation error | {st['max_patch_conservation_error']:.2e} | 1e-9 |",
                  f"| max \\|base − fully blurred score\\| | {st['max_base_vs_fully_blurred']:.2e} | 1e-5 |",
                  f"| max \\|score − 1\\| | {st['max_score_vs_1']:.2e} | 1e-5 |",
                  f"| SHAP model evaluations per image | {st['shap_evaluations_min_max'][0]}–{st['shap_evaluations_min_max'][1]} | ≤ 500 |",
                  f"| base value (fully blurred score) min / mean / max | {st['base_value_min_mean_max'][0]:.3f} / {st['base_value_min_mean_max'][1]:.3f} / {st['base_value_min_mean_max'][2]:.3f} | |",
                  f"| negative patch values (images with any) | {st['negative_patch_values']} ({st['images_with_negative_patch_values']}) | |",
                  f"| total SHAP explanation time / total run time (last session) | {st['shap_runtime_seconds_total']:.0f} s / {st['total_run_runtime_seconds']:.0f} s | |", "",
                  "Per-image SHAP runtime and model-evaluation counts are in `full_shap_run.log` and `image_summary.csv`. "
                  "The source-faithfulness rows and the five result metrics are not summarised here; the five-metric table is Phase 7.", ""]
    lines += ["## All checks", "", "| Group | Check | Result | Value | Limit |", "|---|---|:---:|---|---|"]
    for c in payload["checks"]:
        value = str(c["value"]).replace("|", "/") if c["value"] is not None else ""
        lines.append(f"| {c['group']} | {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {value[:160]} | {c['limit'] if c['limit'] is not None else ''} |")
    lines += ["", f"`failed_images.csv`: {payload['counts']['failed_images']} rows (header only = no failed image).", ""]
    (REPORT_DIR / "full_shap_run_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 full SHAP run: preconditions, (run), validation, reports.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true", help="validate a run started manually and write the reports")
    mode.add_argument("--run", action="store_true", help="run (or resume) SHAP from here, then validate")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log(f"\n######## Phase 6 driver session {now()} ({'validate only' if args.validate_only else 'run + validate'})")
    log(f"sys.executable: {sys.executable}  (Python {platform.python_version()})")
    pre = preconditions()
    if not all(c["passed"] for c in CHECKS):
        log("Precondition failed; not running SHAP.")
        return write_outputs(started, pre, None)
    code = None if args.validate_only else run_shap()
    result = validate(pre, code) if (VALUES / "image_summary.csv").exists() else None
    if result is None:
        check("run produced image_summary.csv", False, group="run")
    return write_outputs(started, pre, result)


if __name__ == "__main__":
    sys.exit(main())
