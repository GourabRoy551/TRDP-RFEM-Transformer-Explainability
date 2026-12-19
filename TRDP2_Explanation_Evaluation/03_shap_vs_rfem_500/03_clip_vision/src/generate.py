"""Resumable CLIP Vision RFEM generator (literal_trdp1: full-matrix K-sigma, value-preserving filter, CLS readout).

Per image: SHA-256 verified against the frozen manifest before inference; the completed SHAP project's own
preprocessing (``model_wrapper.prepare_model_input``: CLIPImageProcessor resize shortest edge 224 + centre crop 224,
un-normalized [0, 1] HWC) followed by its CLIP mean/std normalization (the exact tensor arithmetic of
``ClipImageSimilarity.embed``); one CLIPVisionModel forward pass (eager, 12 layers x 12 heads, 50 tokens); one
per-head rollout; the CLS row without the CLS column for every K = 49 patch values in 7x7 row-major order.

Records are written atomically per image; a checkpoint (progress + consolidated CSVs) every 25 new records;
failures become explicit failure records; reruns resume and refuse records produced with other settings.

Examples (from clip_vision_rfem_500/):
    & '__RFEM_PYTHON__' src\\generate.py --ids-file config/smoke_set.json --out outputs/values/smoke
    & '__RFEM_PYTHON__' src\\generate.py --out outputs/values/full
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Iterable, Sequence

sys.dont_write_bytecode = True  # importing the SHAP project's modules must never write into its folders

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
TRDP2 = ROOT.parent
VISION_SRC = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500" / "src"
VISION_METRICS_SRC = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500_metrics" / "src"
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(VISION_SRC))
sys.path.insert(0, str(VISION_METRICS_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import attention_extraction as ex  # noqa: E402
import rfem_core as core  # noqa: E402
from p01_paths import read_json, sha256_file, sha256_text, utc_now, write_json  # noqa: E402
from model_wrapper import ClipImageSimilarity, crop_box_in_original, load_rgb, prepare_model_input  # noqa: E402
from pointing_geometry import patch_centre  # noqa: E402

SCHEMA_VERSION = "clip_vision_rfem_record_v1"
ADAPTER = "clip_vision"
PRIMARY = "literal_trdp1"
VARIANTS = (PRIMARY,)
GRID, PATCH, SIDE, TOKENS = 7, 32, 224, 50
VOLATILE_KEYS = ("runtime", "created_utc")


class RecordError(RuntimeError):
    """An image violated a generation invariant; it becomes a failure record."""


# ── configuration ───────────────────────────────────────────────────────────
def load_settings(device: str = "cpu") -> dict:
    config = read_json(EXP / "config" / "experiment_config.json")
    if config["baseline_mode"] != PRIMARY or config["filter_behavior"] != "value_preserving":
        raise RuntimeError("frozen CLIP Vision config is not literal_trdp1 / value_preserving")
    if config["k_values"] != list(core.K_VALUES):
        raise RuntimeError("K values differ from the shared core")
    code = {name: sha256_file(path) for name, path in {
        "rfem_core.py": ROOT / "shared" / "src" / "rfem_core.py",
        "attention_extraction.py": ROOT / "shared" / "src" / "attention_extraction.py",
        "generate.py": EXP / "src" / "generate.py",
        "shap_model_wrapper.py": VISION_SRC / "model_wrapper.py",
        "shap_pointing_geometry.py": VISION_METRICS_SRC / "pointing_geometry.py",
    }.items()}
    settings = {
        "experiment": EXP.name,
        "schema_version": SCHEMA_VERSION,
        "adapter": ADAPTER,
        "baseline_mode": config["baseline_mode"],
        "primary_filter_behavior": config["filter_behavior"],
        "stats_region": config["stats_region"],
        "k_values": config["k_values"],
        "model": config["model"],
        "preprocessing": "SHAP project model_wrapper.prepare_model_input (CLIPImageProcessor resize shortest edge 224, "
                         "bicubic, centre crop 224, rescale 1/255, no normalization) + ClipImageSimilarity.embed "
                         "mean/std normalization arithmetic",
        "device": device,
        "dtype": "float32",
        "spec_lock_sha256": sha256_file(ROOT / "SPEC_LOCK.json"),
        "input_sha256": config["input"]["sha256"],
        "code_sha256": code,
        "checkpoint_interval": int(config.get("checkpoint_interval", 25)),
    }
    settings["signature"] = sha256_text(json.dumps(settings, sort_keys=True))
    return settings


# ── inputs ──────────────────────────────────────────────────────────────────
def image_rows(ids: Sequence[str] | None = None) -> list[dict]:
    manifest = read_json(EXP / "data" / "input_manifest.json")
    if sha256_file(EXP / "data" / "images.csv") != manifest["sha256"]:
        raise RuntimeError("frozen images.csv hash mismatch")
    with (EXP / "data" / "images.csv").open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    rows = []
    for item, row in zip(manifest["images"], csv_rows, strict=True):
        if item["image_id"] != row["image_id"] or item["sha256"] != row["sha256"]:
            raise RuntimeError("input manifest and images.csv disagree")
        rows.append({"row_index": item["order"], "image_id": item["image_id"], "path": item["image_path_absolute"],
                     "relative_path": item["image_path_relative"], "width": item["width"], "height": item["height"],
                     "sha256": item["sha256"]})
    if ids is None:
        return rows
    known = {r["image_id"] for r in rows}
    missing = [i for i in ids if i not in known]
    if missing:
        raise KeyError(f"unknown image ids {missing}")
    wanted = set(ids)
    return [r for r in rows if r["image_id"] in wanted]  # manifest order


# ── models and preprocessing ────────────────────────────────────────────────
def load_models(settings: dict) -> dict:
    processor, model = ex.load_clip_vision(settings["device"])
    normalizer = ClipImageSimilarity(model=None, processor=processor, device=torch.device(settings["device"]))
    return {"processor": processor, "model": model, "normalizer": normalizer}


def shap_pixel_values(model_input_hwc: np.ndarray, normalizer: ClipImageSimilarity) -> torch.Tensor:
    """The exact pixel tensor ClipImageSimilarity.embed feeds the CLIP vision tower."""
    batch = np.asarray(model_input_hwc, dtype=np.float32)
    if batch.ndim == 3:
        batch = batch[None]
    pixels = torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2).to(normalizer.device)
    return (pixels - normalizer.mean) / normalizer.std


def patch_geometry(crop: Sequence[float]) -> list[dict]:
    out = []
    for index in range(GRID * GRID):
        (row, col), (cx, cy), (ox, oy) = patch_centre(index, (GRID, GRID), PATCH, crop)
        out.append({"index": index, "row": row, "col": col, "input_centre": [cx, cy], "original_centre": [ox, oy],
                    "input_box": [col * PATCH, row * PATCH, (col + 1) * PATCH, (row + 1) * PATCH]})
    return out


# ── one image ───────────────────────────────────────────────────────────────
def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def build_record(row: dict, models: dict, settings: dict) -> dict:
    t0 = time.perf_counter()
    path = Path(row["path"])
    if not path.is_file():
        raise RecordError(f"missing image file {path}")
    actual = sha256_file(path)
    if actual != row["sha256"]:
        raise RecordError(f"image SHA-256 mismatch ({actual} != {row['sha256']})")
    pil = load_rgb(str(path))
    if (pil.width, pil.height) != (int(row["width"]), int(row["height"])):
        raise RecordError("image size differs from the manifest")
    processor = models["processor"]
    model_input = prepare_model_input(pil, processor)
    if model_input.shape != (SIDE, SIDE, 3) or model_input.min() < 0 or model_input.max() > 1:
        raise RecordError(f"unexpected model input {model_input.shape} [{model_input.min()}, {model_input.max()}]")
    pixel_values = shap_pixel_values(model_input, models["normalizer"])
    crop = crop_box_in_original(pil.width, pil.height, processor)
    t1 = time.perf_counter()

    attentions = ex.clip_vision_attentions(models["model"], pixel_values)["attentions"]
    if len(attentions) != 12 or any(tuple(a.shape) != (1, 12, TOKENS, TOKENS) for a in attentions):
        raise RecordError("attention is not 12 layers x 12 heads x 50 x 50")
    if not all(torch.isfinite(a).all() for a in attentions):
        raise RecordError("non-finite attention")
    t2 = time.perf_counter()

    result = core.compute_rfem(attentions, adapter=ADAPTER, filter_behavior=settings["primary_filter_behavior"],
                               k_values=settings["k_values"], with_standard_rollout=True)
    if not torch.isfinite(result.head_rollouts).all():
        raise RecordError("non-finite rollout")
    per_k = {}
    for k, kr in result.per_k.items():
        patches = [float(x) for x in kr.readout.tolist()]
        if len(patches) != GRID * GRID or not _finite(patches):
            raise RecordError(f"readout at K={k} is not 49 finite values")
        diag = core.score_diagnostics(patches)
        row0 = kr.aggregated[0]
        per_k[repr(k)] = {
            "k": k,
            "means": [float(x) for x in kr.means], "stds": [float(x) for x in kr.stds],
            "thresholds": [float(x) for x in kr.thresholds],
            "kept_per_head": kr.kept_per_head, "readout_row_kept_per_head": kr.readout_row_kept_per_head,
            "patch_values": patches,
            "patch_grid": [patches[r * GRID:(r + 1) * GRID] for r in range(GRID)],
            "ranking": core.stable_rank(patches),
            "diagnostics": diag,
            "n_nonzero_patches": diag["n_nonzero"],
            "retained_patch_fraction": diag["nonzero_fraction"],
            "is_empty": diag["is_empty"],
            "ranking_is_meaningful": not diag["is_empty"],
            "top_patch": core.stable_rank(patches)[0],
            "cls_self_score": float(row0[0]),
            "cls_sink_mass_fraction": core.column_mass_fraction(row0, 0),
        }
    t3 = time.perf_counter()
    return {
        "schema_version": SCHEMA_VERSION,
        "settings_signature": settings["signature"],
        "row_index": int(row["row_index"]),
        "image_id": row["image_id"],
        "image_path": row["relative_path"],
        "image_sha256": actual,
        "sha256_verified_before_inference": True,
        "preprocessing": {
            "original_size": [pil.width, pil.height],
            "aspect_ratio": pil.width / pil.height,
            "crop_box_original": list(crop),
            "crop_fraction_kept": (crop[2] - crop[0]) * (crop[3] - crop[1]) / (pil.width * pil.height),
            "model_input_shape": list(model_input.shape),
            "model_input_sha256": sha256_text(model_input.tobytes().hex()),
            "pixel_values_shape": list(pixel_values.shape),
        },
        "patch_geometry": patch_geometry(crop),
        "attention": {"layers": len(attentions), "heads": int(attentions[0].shape[1]), "tokens": TOKENS,
                      "attn_implementation": models["model"].config._attn_implementation},
        "rfem": {
            "head_weights": [float(w) for w in result.weights],
            "sum_head_weights": float(result.weights.sum()),
            "prefilter_cls_self_per_head": [float(x) for x in result.head_rollouts[:, 0, 0]],
            "prefilter_cls_to_patches_mass_per_head": [float(x) for x in result.head_rollouts[:, 0, 1:].sum(dim=-1)],
            "prefilter_max_patch_entry_per_head": [float(x) for x in result.head_rollouts[:, 0, 1:].max(dim=-1).values],
            "standard_rollout_cls_patches": [float(x) for x in result.standard_rollout[0, 1:]],
            "variants": {PRIMARY: {"filter_behavior": settings["primary_filter_behavior"], "per_k": per_k}},
        },
        "runtime": {"load_preprocess_s": t1 - t0, "forward_s": t2 - t1, "rfem_s": t3 - t2, "total_s": t3 - t0,
                    "device": settings["device"]},
        "created_utc": utc_now(),
    }


# ── run loop with resume / checkpoints / failures ───────────────────────────
def load_valid_record(path: Path, row: dict, settings: dict) -> dict:
    record = read_json(path)
    if record.get("settings_signature") != settings["signature"]:
        raise RuntimeError(f"{path} was produced with different settings; refusing to mix results "
                           f"(move the output folder away to start a new run)")
    if record["image_id"] != row["image_id"] or record["image_sha256"] != row["sha256"]:
        raise RuntimeError(f"{path} does not belong to {row['image_id']}")
    return record


def run(rows: list[dict], out_dir: Path, settings: dict, *, tag: str, limit: int | None = None,
        fail_ids: Sequence[str] = (), logger: logging.Logger | None = None, models: dict | None = None) -> dict:
    logger = logger or logging.getLogger("clip_vision_rfem")
    records_dir, failures_dir = out_dir / "records", out_dir / "failures"
    records_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run_settings.json", settings)
    progress_path = out_dir / "progress.json"
    done, todo = [], []
    for row in rows:
        path = records_dir / f"{row['image_id']}.json"
        if path.exists():
            load_valid_record(path, row, settings)
            done.append(row["image_id"])
        else:
            todo.append(row)
    resumed_from = len(done)
    logger.info("[%s] %d images: %d already complete, %d to process", tag, len(rows), resumed_from, len(todo))
    models = models or load_models(settings)
    new, failed = 0, []
    started = time.perf_counter()
    for row in todo:
        if limit is not None and new + len(failed) >= limit:
            break
        iid = row["image_id"]
        try:
            if iid in fail_ids:
                raise RecordError("injected failure (test)")
            record = build_record(row, models, settings)
            write_json(records_dir / f"{iid}.json", record)
            stale = failures_dir / f"{iid}.json"
            if stale.exists():
                stale.unlink()
            done.append(iid)
            new += 1
            empties = "".join("E" if record["rfem"]["variants"][PRIMARY]["per_k"][k]["is_empty"] else "."
                              for k in ("0.0", "0.3", "0.5", "1.0"))
            logger.info("[%s] %s ok (%dx%d, empty K0/0.3/0.5/1.0=%s, %.3fs)", tag, iid, row["width"], row["height"],
                        empties, record["runtime"]["total_s"])
        except Exception as exc:
            failed.append(iid)
            write_json(failures_dir / f"{iid}.json", {
                "image_id": iid, "row_index": row["row_index"], "settings_signature": settings["signature"],
                "error": repr(exc), "traceback": traceback.format_exc(), "created_utc": utc_now()})
            logger.error("[%s] %s FAILED: %r", tag, iid, exc)
        if (new + len(failed)) and (new + len(failed)) % settings["checkpoint_interval"] == 0:
            checkpoint(rows, out_dir, settings, progress_path, tag, resumed_from, started, final=False)
            logger.info("[%s] checkpoint: %d new records, %d failures", tag, new, len(failed))
    return checkpoint(rows, out_dir, settings, progress_path, tag, resumed_from, started, final=True)


def checkpoint(rows, out_dir, settings, progress_path, tag, resumed_from, started, final: bool) -> dict:
    complete = [r["image_id"] for r in rows if (out_dir / "records" / f"{r['image_id']}.json").exists()]
    failures = sorted(p.stem for p in (out_dir / "failures").glob("*.json"))
    consolidate(rows, out_dir)
    progress = {
        "tag": tag, "settings_signature": settings["signature"], "updated_utc": utc_now(),
        "rows": len(rows), "complete": len(complete), "failures": failures,
        "missing": [r["image_id"] for r in rows if r["image_id"] not in set(complete)],
        "resumed_from_existing_records": resumed_from, "final": final,
        "status": "complete" if len(complete) == len(rows) and not failures else "incomplete",
        "elapsed_s_this_invocation": time.perf_counter() - started,
    }
    write_json(progress_path, progress)
    return progress


# ── consolidation ───────────────────────────────────────────────────────────
def _write_csv(path: Path, header: list[str], rows: Iterable[list]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(tmp, path)


def consolidate(rows: list[dict], out_dir: Path) -> None:
    records = [read_json(out_dir / "records" / f"{r['image_id']}.json") for r in rows
               if (out_dir / "records" / f"{r['image_id']}.json").exists()]
    images, patches, heads = [], [], []
    for rec in records:
        pre, rf = rec["preprocessing"], rec["rfem"]
        for variant, block in rf["variants"].items():
            for key, e in block["per_k"].items():
                d = e["diagnostics"]
                images.append([rec["row_index"], rec["image_id"], pre["original_size"][0], pre["original_size"][1],
                               repr(pre["aspect_ratio"]), ";".join(f"{v:.6f}" for v in pre["crop_box_original"]),
                               repr(pre["crop_fraction_kept"]), variant, block["filter_behavior"], e["k"],
                               e["n_nonzero_patches"], repr(e["retained_patch_fraction"]), int(e["is_empty"]),
                               d["n_tie_groups"], d["n_tied_units"], d["n_nonzero_tied_units"], int(d["has_ties"]),
                               e["top_patch"], repr(d["max_score"]), repr(e["cls_self_score"]),
                               repr(e["cls_sink_mass_fraction"]), repr(rf["sum_head_weights"]),
                               repr(float(np.mean(rf["prefilter_cls_self_per_head"]))), repr(rec["runtime"]["total_s"])])
                rank = {p: i + 1 for i, p in enumerate(e["ranking"])}
                for g in rec["patch_geometry"]:
                    p = g["index"]
                    patches.append([rec["row_index"], rec["image_id"], variant, e["k"], p, g["row"], g["col"],
                                    repr(g["input_centre"][0]), repr(g["input_centre"][1]),
                                    repr(g["original_centre"][0]), repr(g["original_centre"][1]),
                                    repr(e["patch_values"][p]), rank[p], int(e["is_empty"])])
                for h in range(len(rf["head_weights"])):
                    heads.append([rec["row_index"], rec["image_id"], variant, e["k"], h, repr(e["means"][h]),
                                  repr(e["stds"][h]), repr(e["thresholds"][h]), repr(rf["head_weights"][h]),
                                  e["kept_per_head"][h], e["readout_row_kept_per_head"][h],
                                  repr(rf["prefilter_cls_self_per_head"][h]),
                                  repr(rf["prefilter_max_patch_entry_per_head"][h])])
    _write_csv(out_dir / "image_level.csv",
               ["row_index", "image_id", "width", "height", "aspect_ratio", "crop_box_original", "crop_fraction_kept",
                "variant", "filter_behavior", "k", "n_nonzero_patches", "retained_patch_fraction", "is_empty",
                "n_tie_groups", "n_tied_patches", "n_nonzero_tied_patches", "has_ties", "top_patch", "max_patch_score",
                "cls_self_score", "cls_sink_mass_fraction", "sum_head_weights", "prefilter_cls_self_mean",
                "runtime_total_s"], images)
    _write_csv(out_dir / "patch_level.csv",
               ["row_index", "image_id", "variant", "k", "patch_index", "row", "col", "input_centre_x", "input_centre_y",
                "original_centre_x", "original_centre_y", "score", "rank", "map_is_empty"], patches)
    _write_csv(out_dir / "head_level.csv",
               ["row_index", "image_id", "variant", "k", "head", "mean", "std", "threshold", "weight", "kept",
                "readout_row_kept", "prefilter_cls_self", "prefilter_max_patch_entry"], heads)
    failures = sorted((out_dir / "failures").glob("*.json"))
    _write_csv(out_dir / "failures.csv", ["image_id", "row_index", "error", "created_utc"],
               [[f["image_id"], f["row_index"], f["error"], f["created_utc"]] for f in map(read_json, failures)])


# ── CLI ─────────────────────────────────────────────────────────────────────
def make_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"clip_vision_rfem.{log_path.stem}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output folder, relative to clip_vision_rfem_500/")
    parser.add_argument("--ids", help="comma-separated image ids")
    parser.add_argument("--ids-file", help="JSON file with an 'ids' list")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-name")
    args = parser.parse_args(argv)
    ids = args.ids.split(",") if args.ids else (read_json(EXP / args.ids_file)["ids"] if args.ids_file else None)
    rows = image_rows(ids)
    out_dir = EXP / args.out
    tag = args.log_name or args.out.replace("\\", "/").replace("outputs/values/", "").replace("/", "_")
    logger = make_logger(EXP / "outputs" / "logs" / f"generate_{tag}.log")
    settings = load_settings(args.device)
    progress = run(rows, out_dir, settings, tag=tag, limit=args.limit, logger=logger)
    logger.info("[%s] status=%s complete=%d/%d failures=%s", tag, progress["status"], progress["complete"],
                progress["rows"], progress["failures"])
    return 0 if not progress["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
