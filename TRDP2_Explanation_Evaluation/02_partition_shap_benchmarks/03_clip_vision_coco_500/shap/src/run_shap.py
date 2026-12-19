"""Command-line entry point for the 500-image COCO val2017 CLIP Vision Partition-SHAP experiment.

Port of ``../../clip_vision_shap/src/run_shap.py``. The explanation itself is unchanged:
same model, 224x224 CLIP crop, 128x128 box-blur masker, PartitionExplainer with
max_evals=500, 7x7 patch aggregation, faithfulness fractions and seed. The scientific
modules (model_wrapper, patch_aggregation, evaluate_faithfulness) are byte-identical
copies of the reference (enforced by tests/test_port.py).

Changes for 500 images:
* pre-run gate: data/images.csv must match the frozen Phase 2 SHA-256 and image count;
* per-image checkpoints (values/<run>/per_image/<id>.json + .npz) and ``--resume``;
* stability image ID from config.json (one image, the first in selection order, like I1);
* per-image figure policy and format/dpi from config.json (default = reference PNG + PDF,
  200 dpi); paginated overview gallery and global plot; progress / ETA lines;
* model building is injectable (tests use a fake scorer); eval-mode and parameter-checksum gates;
* tqdm progress bar over the images (``--no-progress-bar`` to disable) plus one log line per image
  with its wall time and model-evaluation count;
* explicit validation gates (evaluation/<run>/gates.json); exit code 1 if any gate fails.
The output files keep the reference names and columns so the metrics project can read them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:  # progress bar only; no effect on any computed value
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fall back to plain progress lines
    tqdm = None

try:
    import shap  # must be imported before torch in the rfem environment (pyarrow DLL issue)
except ImportError:  # Produce a clearer project-specific error in main().
    shap = None

from evaluate_faithfulness import compute_faithfulness, stability_row
from make_plots import (
    build_run_report,
    configure_per_image,
    save_faithfulness_plot,
    save_global_patch_plot,
    save_original_and_input,
    save_overview_gallery,
    save_patch_bar,
    save_patch_overlay,
    save_pixel_map,
)
from model_wrapper import (
    ClipImageSimilarity,
    choose_device,
    crop_box_in_original,
    load_model_and_processor,
    load_rgb,
    prepare_model_input,
)
from patch_aggregation import (
    box_blur,
    calculate_additivity,
    patch_grid,
    patch_label,
    patch_rows,
    pixel_map,
    unpack_image_explanation,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR / "config.json"
REFERENCE_PROJECT = PROJECT_DIR.parents[1] / "clip_vision_shap"
# Settings that must be identical when resuming a run.
RESUME_KEYS = ("model_name", "max_evals", "blur_kernel", "patch_size", "faithfulness_fractions", "random_repeats",
               "seed", "stability_max_evals", "no_faithfulness", "no_stability", "input_sha256")


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("The top level of config.json must be a JSON object.")
    return config


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_DIR / path).resolve()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    known, _ = config_parser.parse_known_args(argv)
    settings = load_config(known.config)

    parser = argparse.ArgumentParser(
        parents=[config_parser],
        description="Explain CLIP ViT-B/32 image embeddings of 500 COCO val2017 images with Partition SHAP.",
    )
    parser.add_argument("--input", type=Path, default=project_path(settings.get("input_path", "data/images.csv")))
    parser.add_argument("--output-root", type=Path, default=project_path(settings.get("output_root", "outputs")))
    parser.add_argument("--run-name", default=settings.get("run_name"), help="Shared subfolder name under values, plots, and evaluation.")
    parser.add_argument("--model-name", default=settings.get("model_name", "openai/clip-vit-base-patch32"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=settings.get("device", "auto"))
    parser.add_argument("--max-evals", type=int, default=int(settings.get("max_evals", 500)))
    parser.add_argument("--batch-size", type=int, default=int(settings.get("batch_size", 32)))
    parser.add_argument("--blur-kernel", type=int, default=int(settings.get("blur_kernel", 128)))
    parser.add_argument("--patch-size", type=int, default=int(settings.get("patch_size", 32)))
    parser.add_argument("--image-ids", nargs="+", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--faithfulness-fractions", type=float, nargs="+",
                        default=settings.get("faithfulness_fractions", [0.1, 0.2, 0.3, 0.5]))
    parser.add_argument("--random-repeats", type=int, default=int(settings.get("faithfulness_random_repeats", 10)))
    parser.add_argument("--seed", type=int, default=int(settings.get("seed", 42)))
    parser.add_argument("--stability-image-ids", nargs="*", default=settings.get("stability_image_ids") or None)
    parser.add_argument("--stability-first-n", type=int, default=int(settings.get("stability_first_n_images", 0)),
                        help="used only when no stability image IDs are given")
    parser.add_argument("--stability-max-evals", type=int, default=int(settings.get("stability_max_evals", 1000)))
    parser.add_argument("--per-image-figures", default=str(settings.get("per_image_figures", "all")),
                        help='"all", "none", or N = figures for the first N selected images')
    parser.add_argument("--per-image-figure-formats", nargs="+", default=settings.get("per_image_figure_formats", ["png"]))
    parser.add_argument("--per-image-figure-dpi", type=int, default=int(settings.get("per_image_figure_dpi", 150)))
    parser.add_argument("--figure-page-size", type=int, default=int(settings.get("figure_page_size", 25)))
    parser.add_argument("--no-faithfulness", action="store_true")
    parser.add_argument("--no-stability", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-progress-bar", action="store_true", help="plain log lines only (no tqdm bar)")
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run with the same settings")
    parser.add_argument("--local-files-only", action="store_true", default=bool(settings.get("local_files_only", True)))
    parser.add_argument("--allow-download", action="store_true", help="Allow Hugging Face downloads (overrides local_files_only).")
    args = parser.parse_args(argv)
    if args.allow_download:
        args.local_files_only = False
    args.expected_image_count = settings.get("expected_image_count")
    args.expected_images_csv_sha256 = settings.get("expected_images_csv_sha256")
    args.gate_tolerances = settings.get("gate_tolerances", {})
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_images(path: Path, check_hashes: bool) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Image list not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"image_id", "image_path"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        rows = list(reader)
    images = []
    for row in rows:
        image_path = Path(row["image_path"])
        image_path = image_path if image_path.is_absolute() else (path.parent.parent / image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"{row['image_id']}: image not found at {image_path}")
        if check_hashes and row.get("sha256") and sha256_file(image_path) != row["sha256"]:
            raise ValueError(f"{row['image_id']}: file changed since data/images.csv was written ({image_path}).")
        images.append({"image_id": row["image_id"].strip(), "path": image_path, "sha256": row.get("sha256", "")})
    return images


def select_images(images: list[dict[str, Any]], image_ids: Sequence[str] | None, max_images: int | None) -> list[dict[str, Any]]:
    selected = images
    if image_ids:
        requested = {value.upper() for value in image_ids}
        selected = [item for item in selected if item["image_id"].upper() in requested]
        found = {item["image_id"].upper() for item in selected}
        if missing := requested - found:
            raise ValueError(f"Unknown image IDs: {sorted(missing)}")
    if max_images is not None:
        if max_images < 1:
            raise ValueError("--max-images must be at least 1.")
        selected = selected[:max_images]
    if not selected:
        raise RuntimeError("No images were selected.")
    return selected


def stability_ids(images: list[dict[str, Any]], explicit: Sequence[str] | None, first_n: int) -> list[str]:
    """Explicit IDs if given, otherwise the first N images of the full list (selection order)."""
    if explicit:
        return [value.upper() for value in explicit]
    return [item["image_id"].upper() for item in images[:max(0, first_n)]]


def figure_ids(selected: list[dict[str, Any]], policy: str) -> set[str]:
    """Which images get per-image figures: "all", "none" or the first N."""
    policy = str(policy).strip().lower()
    if policy == "all":
        return {item["image_id"] for item in selected}
    if policy == "none":
        return set()
    return {item["image_id"] for item in selected[:max(0, int(policy))]}


def make_output_dirs(output_root: Path, run_name: str | None, resume: bool) -> tuple[str, dict[str, Path]]:
    resolved = run_name or datetime.now().strftime("clip_vision_shap_%Y%m%d_%H%M%S")
    directories = {category: output_root / category / resolved for category in ("values", "plots", "evaluation")}
    existing = [p for p in directories.values() if p.exists()]
    if existing and not resume:
        raise FileExistsError("Output for this run already exists (use --resume to continue it): "
                              + ", ".join(str(p) for p in existing))
    for p in directories.values():
        p.mkdir(parents=True, exist_ok=True)
    (directories["values"] / "per_image").mkdir(exist_ok=True)
    return resolved, directories


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("torch", "transformers", "shap", "numpy", "scipy", "matplotlib", "pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def to_builtin(value: Any) -> Any:
    """JSON-safe copy of NumPy scalars / arrays inside dicts and lists."""
    if isinstance(value, dict):
        return {k: to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_record(folder: Path, image_id: str, record: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """Checkpoint one image atomically: arrays first, then the JSON that marks it complete."""
    npz_tmp = folder / f"{image_id}.tmp.npz"
    np.savez_compressed(npz_tmp, **arrays)
    os.replace(npz_tmp, folder / f"{image_id}.npz")
    json_tmp = folder / f"{image_id}.json.tmp"
    json_tmp.write_text(json.dumps(to_builtin(record)), encoding="utf-8")
    os.replace(json_tmp, folder / f"{image_id}.json")


def load_record(folder: Path, image_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    json_path, npz_path = folder / f"{image_id}.json", folder / f"{image_id}.npz"
    if not (json_path.exists() and npz_path.exists()):
        return None
    with np.load(npz_path) as data:
        arrays = {key: data[key] for key in data.files}
    return json.loads(json_path.read_text(encoding="utf-8")), arrays


class BatchedScorer:
    """Split large requests into model-sized batches (used for faithfulness)."""

    def __init__(self, scorer: ClipImageSimilarity, batch_size: int) -> None:
        self.scorer = scorer
        self.batch_size = max(1, batch_size)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        images = np.asarray(images)
        parts = [self.scorer(images[i:i + self.batch_size]) for i in range(0, len(images), self.batch_size)]
        return np.concatenate(parts, axis=0)


def explain_image(scorer: ClipImageSimilarity, model_input: np.ndarray, blurred: np.ndarray,
                  max_evals: int, batch_size: int) -> tuple[np.ndarray, float, int, float]:
    """Run Partition SHAP for one image; returns (HWC values, base, model evals, seconds)."""
    masker = shap.maskers.Image(blurred, shape=model_input.shape)
    explainer = shap.Explainer(scorer, masker, algorithm="partition", output_names=["image_similarity"])
    before = scorer.evaluated_images
    start = time.perf_counter()
    explanation = explainer(model_input[None], max_evals=max_evals, batch_size=batch_size, silent=True)
    seconds = time.perf_counter() - start
    values, base = unpack_image_explanation(explanation, model_input.shape)
    return values, base, scorer.evaluated_images - before, seconds


def evaluate_gates(args: argparse.Namespace, images: list[dict[str, Any]], summaries: list[dict[str, Any]],
                   grids: dict[str, np.ndarray], stability_rows: list[dict[str, Any]], wanted_stability: list[str],
                   model_checks: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run-level validation gates (not result metrics)."""
    tol = {"additivity_residual": 1e-6, "patch_conservation": 1e-9, "original_score_vs_1": 1e-5,
           "base_vs_fully_blurred": 1e-5, **args.gate_tolerances}
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, value: Any, limit: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "value": value, "limit": limit})

    worst = lambda key: max(abs(float(s[key])) for s in summaries) if summaries else float("nan")  # noqa: E731
    add("every selected image explained", len(summaries) == len(images), f"{len(summaries)}/{len(images)}", "all")
    add("image IDs unique", len({s["image_id"] for s in summaries}) == len(summaries), len(summaries), "unique")
    add("additivity |score - (base + sum SHAP)|", worst("additivity_residual") <= tol["additivity_residual"],
        f"{worst('additivity_residual'):.3e}", tol["additivity_residual"])
    add("patch conservation |sum patches - sum pixels|", worst("patch_conservation_error") <= tol["patch_conservation"],
        f"{worst('patch_conservation_error'):.3e}", tol["patch_conservation"])
    score_err = max(abs(float(s["score"]) - 1.0) for s in summaries) if summaries else float("nan")
    add("unmasked image scores 1", score_err <= tol["original_score_vs_1"], f"{score_err:.3e}", tol["original_score_vs_1"])
    add("SHAP base value = fully blurred score", worst("base_minus_fully_blurred") <= tol["base_vs_fully_blurred"],
        f"{worst('base_minus_fully_blurred'):.3e}", tol["base_vs_fully_blurred"])
    evals = [int(s["shap_model_evaluations"]) for s in summaries]
    add("SHAP evaluations within budget", bool(evals) and all(0 < e <= args.max_evals for e in evals),
        f"{min(evals) if evals else 0}-{max(evals) if evals else 0}", f"1-{args.max_evals}")
    rows, cols = (224 // args.patch_size,) * 2
    add("every patch grid is 7x7 and finite", all(g.shape == (rows, cols) and np.all(np.isfinite(g)) for g in grids.values()),
        f"{len(grids)} grids", f"{rows}x{cols}")
    if not args.no_stability:
        done = {r["image_id"].upper() for r in stability_rows}
        expected = {i for i in wanted_stability if i in {s["image_id"].upper() for s in summaries}}
        add("stability re-run done for every subset image", expected <= done, f"{len(done)}/{len(expected)}", "all")
    if model_checks is not None:
        add("model in eval mode (no training)", model_checks["eval_mode"], model_checks["eval_mode"], True)
        add("model parameter checksum unchanged", model_checks["checksum_before"] == model_checks["checksum_after"],
            f"{model_checks['checksum_after']:.10g}", f"{model_checks['checksum_before']:.10g}")
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "tolerances": tol}


def build_clip_scorer(args: argparse.Namespace) -> tuple[Any, Any, Any, Any]:
    """Reference model set-up: frozen CLIP vision tower + projection in eval mode."""
    import torch  # after shap (see the import note above)

    device = choose_device(args.device)
    print(f"Loading {args.model_name} on {device} (local_files_only={args.local_files_only})")
    torch.manual_seed(args.seed)
    model, processor = load_model_and_processor(args.model_name, device, args.local_files_only)
    return ClipImageSimilarity(model, processor, device), processor, device, model


def parameter_checksum(model: Any) -> float:
    """Sum of all parameters (float64); equal before and after = no parameter was updated."""
    return sum(float(parameter.detach().double().sum()) for parameter in model.parameters())


def main(argv: Sequence[str] | None = None, build_scorer=build_clip_scorer) -> int:
    args = parse_args(argv)
    if shap is None:
        raise RuntimeError("SHAP is not installed in this interpreter (use the rfem environment).")

    # ---- pre-run gate: frozen Phase 2 inputs
    input_sha256 = sha256_file(args.input)
    if args.expected_images_csv_sha256 and input_sha256 != args.expected_images_csv_sha256:
        raise RuntimeError(f"{args.input} does not match the frozen SHA-256 {args.expected_images_csv_sha256} (got {input_sha256}).")
    all_images = load_images(args.input, not args.skip_hash_check)
    if args.expected_image_count and len(all_images) != int(args.expected_image_count):
        raise RuntimeError(f"Expected {args.expected_image_count} images, found {len(all_images)}.")
    images = select_images(all_images, args.image_ids, args.max_images)
    wanted_stability = [] if args.no_stability else stability_ids(all_images, args.stability_image_ids, args.stability_first_n)
    with_figures = set() if args.no_figures else figure_ids(images, args.per_image_figures)
    configure_per_image(args.per_image_figure_formats, args.per_image_figure_dpi)

    run_start = time.perf_counter()
    run_name, dirs = make_output_dirs(args.output_root, args.run_name, args.resume)
    record_dir = dirs["values"] / "per_image"
    settings = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    settings["input_sha256"] = input_sha256
    settings_path = dirs["values"] / "run_settings.json"
    if settings_path.exists():
        previous = json.loads(settings_path.read_text(encoding="utf-8"))
        changed = [key for key in RESUME_KEYS if previous.get(key) != settings.get(key)]
        if changed:
            raise RuntimeError(f"Cannot resume {run_name}: settings changed {changed}.")
    else:
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    scorer, processor, device, model = build_scorer(args)
    model_checks = None
    if model is not None:
        model_checks = {"eval_mode": not model.training, "checksum_before": parameter_checksum(model)}
    batched = BatchedScorer(scorer, args.batch_size)

    summaries: list[dict[str, Any]] = []
    all_patch_rows: list[dict[str, Any]] = []
    faithfulness_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    thumbnails: dict[str, np.ndarray] = {}
    grids: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {}
    stability_set = set(wanted_stability)
    resumed = 0

    print(f"Images: {len(images)} | max_evals={args.max_evals} | blur={args.blur_kernel} | stability subset={len(stability_set)} "
          f"| per-image figures={len(with_figures)} | run={run_name}{' (resume)' if args.resume else ''}")
    progress = (tqdm(images, total=len(images), desc=run_name, unit="img", dynamic_ncols=True, file=sys.stderr)
                if tqdm is not None and not args.no_progress_bar else images)
    def say(text: str) -> None:  # per-image log line printed above the bar, flushed immediately
        if hasattr(progress, "write"):
            progress.write(text, file=sys.stdout)
            sys.stdout.flush()
        else:
            print(text, flush=True)

    for position, item in enumerate(progress, start=1):
        image_id = item["image_id"]
        image_start, evals_before = time.perf_counter(), scorer.evaluated_images
        loaded = load_record(record_dir, image_id) if args.resume else None
        if loaded is not None:
            record, image_arrays = loaded
            resumed += 1
        else:
            pil = load_rgb(str(item["path"]))
            original = np.asarray(pil)
            model_input = prepare_model_input(pil, processor)
            blurred = box_blur(model_input, args.blur_kernel)
            scorer.set_reference(model_input)
            score = float(scorer(model_input[None])[0, 0])
            blurred_score = float(scorer(blurred[None])[0, 0])

            values, base, evaluations, seconds = explain_image(scorer, model_input, blurred, args.max_evals, args.batch_size)
            pixels = pixel_map(values)
            grid = patch_grid(pixels, args.patch_size)
            additivity = calculate_additivity(score, base, values)
            conservation = float(grid.sum() - pixels.sum())
            cols = grid.shape[1]
            flat = grid.reshape(-1)
            crop_box = crop_box_in_original(pil.width, pil.height, processor)
            kept = ((crop_box[2] - crop_box[0]) * (crop_box[3] - crop_box[1])) / (pil.width * pil.height)

            summary = {
                "image_id": image_id,
                "image_path": str(item["path"]),
                "sha256": item["sha256"],
                "original_width": pil.width,
                "original_height": pil.height,
                "crop_box_original": ";".join(f"{v:.2f}" for v in crop_box),
                "crop_fraction_kept": kept,
                "score": score,
                "base_value": base,
                "fully_blurred_score": blurred_score,
                "base_minus_fully_blurred": base - blurred_score,
                **additivity,
                "patch_conservation_error": conservation,
                "positive_patch_sum": float(flat[flat > 0].sum()),
                "negative_patch_sum": float(flat[flat < 0].sum()),
                "top_positive_patch": f"{patch_label(int(np.argmax(flat)), cols)} ({flat.max():+.4f})",
                "top_negative_patch": (f"{patch_label(int(np.argmin(flat)), cols)} ({flat.min():+.4f})"
                                       if flat.min() < 0 else "none (all patches >= 0)"),
                "shap_model_evaluations": evaluations,
                "max_evals": args.max_evals,
                "runtime_seconds": seconds,
            }
            record = {"summary": summary, "patch_rows": patch_rows(image_id, grid, args.patch_size),
                      "faithfulness_rows": [], "stability_row": None}
            image_arrays = {
                "pixel_shap": pixels.astype(np.float32),
                "patch_shap": grid,
                "base_value": np.array(base),
                "model_input_uint8": np.round(np.clip(model_input, 0, 1) * 255).astype(np.uint8),
            }
            if not args.no_faithfulness:
                record["faithfulness_rows"] = compute_faithfulness(
                    image_id, model_input, blurred, grid, score, args.faithfulness_fractions,
                    args.patch_size, batched, args.random_repeats, args.seed)
            if image_id.upper() in stability_set:
                rerun_values, _, rerun_evals, rerun_seconds = explain_image(
                    scorer, model_input, blurred, args.stability_max_evals, args.batch_size)
                rerun_grid = patch_grid(pixel_map(rerun_values), args.patch_size)
                row = stability_row(image_id, grid, rerun_grid, (args.max_evals, args.stability_max_evals))
                row.update({"rerun_model_evaluations": rerun_evals, "rerun_runtime_seconds": rerun_seconds})
                record["stability_row"] = row
                image_arrays[f"patch_shap_max_evals_{args.stability_max_evals}"] = rerun_grid
            if image_id in with_figures:
                folder = dirs["plots"] / image_id
                save_original_and_input(image_id, original, model_input, crop_box, folder / f"{image_id}_original_and_input")
                save_patch_overlay(summary, model_input, grid, folder / f"{image_id}_SHAP_patch_overlay", with_values=False)
                save_patch_overlay(summary, model_input, grid, folder / f"{image_id}_SHAP_patch_overlay_values", with_values=True)
                save_pixel_map(summary, model_input, pixels, folder / f"{image_id}_SHAP_pixel_map")
                save_patch_bar(summary, grid, folder / f"{image_id}_SHAP_patch_bar")
            save_record(record_dir, image_id, record, image_arrays)

        summary = record["summary"]
        summaries.append(summary)
        all_patch_rows.extend(record["patch_rows"])
        faithfulness_rows.extend(record["faithfulness_rows"])
        if record["stability_row"]:
            stability_rows.append(record["stability_row"])
        grids[image_id] = np.asarray(image_arrays["patch_shap"], dtype=np.float64)
        thumbnails[image_id] = image_arrays["model_input_uint8"]
        arrays[f"{image_id}_pixel_shap"] = image_arrays["pixel_shap"]
        arrays[f"{image_id}_patch_shap"] = grids[image_id]
        arrays[f"{image_id}_base_value"] = image_arrays["base_value"]
        rerun_key = f"patch_shap_max_evals_{args.stability_max_evals}"
        if rerun_key in image_arrays:
            arrays[f"{image_id}_{rerun_key}"] = image_arrays[rerun_key]
        elapsed = time.perf_counter() - run_start
        eta = elapsed / position * (len(images) - position)
        say(f"  [{position}/{len(images)}] {image_id}: base={summary['base_value']:.4f} sum={summary['sum_shap_values']:+.4f} "
            f"residual={summary['additivity_residual']:.2e} evals={summary['shap_model_evaluations']}"
            + (" (resumed from checkpoint)" if loaded is not None else
               f" | image {time.perf_counter() - image_start:.1f} s, model evaluations this image "
               f"{scorer.evaluated_images - evals_before}")
            + f" | elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min")
        if hasattr(progress, "set_postfix"):
            progress.set_postfix(resumed=resumed, refresh=False)
    if hasattr(progress, "close"):
        progress.close()

    write_csv(dirs["values"] / "image_summary.csv", summaries)
    write_csv(dirs["values"] / "patch_shap_values.csv", all_patch_rows)
    np.savez_compressed(dirs["values"] / "shap_arrays.npz", **arrays)
    if faithfulness_rows:
        write_csv(dirs["evaluation"] / "faithfulness.csv", faithfulness_rows)
    if stability_rows:
        write_csv(dirs["evaluation"] / "stability.csv", stability_rows)
    if not args.no_figures:
        save_global_patch_plot(grids, dirs["plots"] / "mean_absolute_patch_shap")  # paginated above 50 images
        ids = list(thumbnails)
        pages = math.ceil(len(ids) / args.figure_page_size)
        for page in range(pages):
            chunk = ids[page * args.figure_page_size:(page + 1) * args.figure_page_size]
            save_overview_gallery({i: thumbnails[i].astype(np.float32) / 255.0 for i in chunk}, {i: grids[i] for i in chunk},
                                  dirs["plots"] / "overview" / f"all_images_patch_shap_overview_page_{page + 1:02d}")
        if faithfulness_rows:
            save_faithfulness_plot(faithfulness_rows, dirs["evaluation"] / "faithfulness_curves")

    if model_checks is not None:
        model_checks["checksum_after"] = parameter_checksum(model)
    gates = evaluate_gates(args, images, summaries, grids, stability_rows, wanted_stability, model_checks)
    (dirs["evaluation"] / "gates.json").write_text(json.dumps(to_builtin(gates), indent=2), encoding="utf-8")
    config = dict(settings)
    config.update({
        "run_name": run_name,
        "values_dir": str(dirs["values"]),
        "plots_dir": str(dirs["plots"]),
        "evaluation_dir": str(dirs["evaluation"]),
        "device_resolved": str(device),
        "explained_output": "cosine(CLIP image embedding of masked image, CLIP image embedding of original image)",
        "masker": f"shap.maskers.Image with precomputed box blur ({args.blur_kernel}x{args.blur_kernel}, mirror border)",
        "model_input": "CLIPImageProcessor resize shortest edge + centre crop 224, CLIP mean/std normalisation inside the wrapper",
        "reference_project": str(REFERENCE_PROJECT),
        "stability_image_ids_resolved": wanted_stability,
        "images_explained": len(summaries),
        "images_resumed_from_checkpoint": resumed,
        "gates_passed": gates["passed"],
        "versions": package_versions(),
        "python_executable": sys.executable,
        "total_runtime_seconds": time.perf_counter() - run_start,
        "total_model_image_evaluations_this_session": scorer.evaluated_images,
        "total_forward_batches_this_session": scorer.forward_batches,
    })
    (dirs["values"] / "config.json").write_text(json.dumps(to_builtin(config), indent=2), encoding="utf-8")
    (dirs["evaluation"] / "run_report.md").write_text(
        build_run_report(config, summaries, faithfulness_rows, stability_rows, gates), encoding="utf-8")
    worst = max(abs(s["additivity_residual"]) for s in summaries)
    print(f"Done in {config['total_runtime_seconds']:.1f}s. Max additivity residual {worst:.2e}. "
          f"Gates: {'PASS' if gates['passed'] else 'FAIL'} ({sum(c['passed'] for c in gates['checks'])}/{len(gates['checks'])}).")
    print(f"Report: {dirs['evaluation'] / 'run_report.md'}")
    return 0 if gates["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
