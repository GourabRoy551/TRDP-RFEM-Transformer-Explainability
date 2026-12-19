"""Prompt 01: validate and freeze inputs, snapshot TRDP1 sources, scaffold folders, write SOURCE_MANIFEST.json.

Idempotent and non-destructive: an existing frozen copy is only re-verified, never overwritten.
A hash mismatch against an existing frozen copy is a hard failure.

Run:
    & '__RFEM_PYTHON__' shared\\src\\freeze_inputs.py
"""

from __future__ import annotations

import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p01_paths import (  # noqa: E402
    BASELINE_MODE, EVALUATION_CSV, EXPECTED_EVALUATION_SHA256, EXPECTED_IMAGES_CSV_SHA256,
    EXPECTED_SENTENCE_ORDER_SHA256, EXPERIMENT_SUBDIRS, EXPERIMENTS, IMAGES_BASE, IMAGES_CSV,
    K_VALUES, MODELS, ROOT, SNAPSHOT_DIR, SST_DIR, TEXT_METRICS_DIR, TEXT_SHAP_DIR, TRDP1_CONTEXT,
    TRDP1_SCRIPTS, VISION_METRICS_DIR, VISION_SHAP_DIR, make_read_only, read_json, sha256_file,
    sha256_text, utc_now, write_json,
)

EVAL_COLUMNS = ["sentence_id", "text", "gold_label", "source_split", "source_row_id", "selection_seed",
                "clip_bpe_token_count", "over_clip_token_limit", "text_sha256", "normalized_text_sha256"]
IMAGE_COLUMNS = ["image_id", "image_path", "width", "height", "sha256"]


class FreezeError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FreezeError(message)


# ── scaffold ────────────────────────────────────────────────────────────────
def scaffold() -> list[str]:
    created = []
    for exp_dir in EXPERIMENTS.values():
        for sub in EXPERIMENT_SUBDIRS:
            path = exp_dir / sub
            if not path.exists():
                created.append(str(path.relative_to(ROOT)))
            path.mkdir(parents=True, exist_ok=True)
    for path in [ROOT / "shared" / "src", ROOT / "shared" / "tests" / "fixtures", ROOT / "shared" / "reports",
                 ROOT / "tests", SNAPSHOT_DIR]:
        if not path.exists():
            created.append(str(path.relative_to(ROOT)))
        path.mkdir(parents=True, exist_ok=True)
    return created


# ── input validation ────────────────────────────────────────────────────────
def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def validate_sentences(path: Path) -> dict:
    columns, rows = read_csv_rows(path)
    ids = [r["sentence_id"] for r in rows]
    labels = Counter(r["gold_label"] for r in rows)
    text_hash_mismatch = [r["sentence_id"] for r in rows if sha256_text(r["text"]) != r["text_sha256"]]
    empty_text = [r["sentence_id"] for r in rows if not r["text"].strip()]
    over_limit = [r["sentence_id"] for r in rows if r["over_clip_token_limit"] != "0"]
    checks = {
        "columns_match": columns == EVAL_COLUMNS,
        "exactly_500_rows": len(rows) == 500,
        "unique_sentence_ids": len(set(ids)) == len(ids) == 500,
        "exactly_250_neg": labels.get("NEG", 0) == 250,
        "exactly_250_pos": labels.get("POS", 0) == 250,
        "only_neg_pos_labels": set(labels) == {"NEG", "POS"},
        "no_empty_text": not empty_text,
        "row_text_sha256_consistent": not text_hash_mismatch,
        "no_row_over_clip_token_limit": not over_limit,
        "order_fingerprint_matches_shap_manifest": sha256_text("\n".join(ids)) == EXPECTED_SENTENCE_ORDER_SHA256,
        "file_sha256_matches_shap_manifest": sha256_file(path) == EXPECTED_EVALUATION_SHA256,
    }
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "columns": columns,
        "rows": len(rows),
        "unique_ids": len(set(ids)),
        "class_counts": dict(sorted(labels.items())),
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
        "sentence_order_sha256": sha256_text("\n".join(ids)),
        "max_clip_bpe_token_count": max(int(r["clip_bpe_token_count"]) for r in rows),
        "text_hash_mismatches": text_hash_mismatch,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def validate_images(path: Path) -> tuple[dict, list[dict]]:
    columns, rows = read_csv_rows(path)
    ids = [r["image_id"] for r in rows]
    rel_paths = [r["image_path"] for r in rows]
    per_image, missing, mismatched = [], [], []
    for order, row in enumerate(rows):
        image_path = (IMAGES_BASE / row["image_path"]).resolve()
        exists = image_path.is_file()
        actual = sha256_file(image_path) if exists else None
        if not exists:
            missing.append(row["image_id"])
        elif actual != row["sha256"]:
            mismatched.append(row["image_id"])
        per_image.append({
            "order": order,
            "image_id": row["image_id"],
            "image_path_relative": row["image_path"],
            "image_path_absolute": str(image_path),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "sha256": row["sha256"],
            "sha256_verified": exists and actual == row["sha256"],
        })
    checks = {
        "columns_match": columns == IMAGE_COLUMNS,
        "exactly_500_rows": len(rows) == 500,
        "unique_image_ids": len(set(ids)) == len(ids) == 500,
        "unique_image_paths": len(set(rel_paths)) == len(rel_paths),
        "all_image_files_exist": not missing,
        "all_image_sha256_match": not mismatched and not missing,
        "file_sha256_matches_shap_config": sha256_file(path) == EXPECTED_IMAGES_CSV_SHA256,
    }
    summary = {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "columns": columns,
        "rows": len(rows),
        "unique_ids": len(set(ids)),
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
        "image_order_sha256": sha256_text("\n".join(ids)),
        "image_content_sha256": sha256_text("\n".join(r["sha256"] for r in rows)),
        "images_base_dir": str(IMAGES_BASE),
        "missing_images": missing,
        "sha256_mismatches": mismatched,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    return summary, per_image


# ── frozen copies ───────────────────────────────────────────────────────────
def freeze_copy(source: Path, destination: Path) -> dict:
    """Byte-identical read-only copy; an existing destination must already match."""
    source_hash = sha256_file(source)
    if destination.exists():
        require(sha256_file(destination) == source_hash,
                f"Frozen copy {destination} differs from {source}; refusing to overwrite.")
        action = "verified_existing"
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        require(sha256_file(destination) == source_hash, f"Copy verification failed for {destination}")
        action = "copied"
    make_read_only(destination)
    return {"source": str(source), "destination": str(destination), "sha256": source_hash, "action": action}


def freeze_manifest(path: Path, payload: dict, identity_keys: list[str]) -> str:
    """Write an immutable JSON manifest once; on reruns verify identity fields instead of rewriting."""
    if path.exists():
        existing = read_json(path)
        for key in identity_keys:
            require(existing.get(key) == payload.get(key),
                    f"Immutable manifest {path} disagrees on '{key}'; refusing to overwrite.")
        make_read_only(path)
        return "verified_existing"
    write_json(path, payload)
    make_read_only(path)
    return "written"


def freeze_text_inputs(sent_summary: dict) -> dict:
    results = {}
    for key in ("bert", "clip_text"):
        data_dir = EXPERIMENTS[key] / "data"
        copy = freeze_copy(EVALUATION_CSV, data_dir / "evaluation_500.csv")
        manifest = {
            "manifest_type": "immutable_local_input_manifest",
            "experiment": EXPERIMENTS[key].name,
            "created_utc": utc_now(),
            "source_path": str(EVALUATION_CSV),
            "local_copy": "data/evaluation_500.csv",
            "sha256": copy["sha256"],
            "rows": sent_summary["rows"],
            "class_counts": sent_summary["class_counts"],
            "first_id": sent_summary["first_id"],
            "last_id": sent_summary["last_id"],
            "sentence_order_sha256": sent_summary["sentence_order_sha256"],
            "order_rule": "rows are processed in file order; sentence_order_sha256 = sha256('\\n'.join(sentence_id))",
            "row_hash_column": "text_sha256 (sha256 of the UTF-8 text field, as written by the source project)",
            "modifications": "none (byte-identical read-only copy)",
        }
        action = freeze_manifest(data_dir / "input_manifest.json", manifest,
                                 ["source_path", "sha256", "rows", "sentence_order_sha256"])
        results[key] = {"copy": copy, "manifest": str(data_dir / "input_manifest.json"), "manifest_action": action}
    return results


def freeze_vision_inputs(img_summary: dict, per_image: list[dict]) -> dict:
    data_dir = EXPERIMENTS["clip_vision"] / "data"
    copy = freeze_copy(IMAGES_CSV, data_dir / "images.csv")
    manifest = {
        "manifest_type": "immutable_local_input_manifest",
        "experiment": EXPERIMENTS["clip_vision"].name,
        "created_utc": utc_now(),
        "source_path": str(IMAGES_CSV),
        "local_copy": "data/images.csv",
        "sha256": copy["sha256"],
        "rows": img_summary["rows"],
        "first_id": img_summary["first_id"],
        "last_id": img_summary["last_id"],
        "image_order_sha256": img_summary["image_order_sha256"],
        "image_content_sha256": img_summary["image_content_sha256"],
        "images_base_dir": str(IMAGES_BASE),
        "order_rule": "rows are processed in file order; image_order_sha256 = sha256('\\n'.join(image_id))",
        "path_rule": "image_path in images.csv is relative to images_base_dir; images are NOT copied, they are "
                     "read in place and must match the per-image sha256 before inference",
        "modifications": "none (byte-identical read-only copy of images.csv)",
        "images": per_image,
    }
    action = freeze_manifest(data_dir / "input_manifest.json", manifest,
                             ["source_path", "sha256", "rows", "image_order_sha256", "image_content_sha256"])
    return {"copy": copy, "manifest": str(data_dir / "input_manifest.json"), "manifest_action": action}


# ── TRDP1 snapshot ──────────────────────────────────────────────────────────
def snapshot_trdp1() -> dict:
    entries = {}
    for key, source in TRDP1_SCRIPTS.items():
        copy = freeze_copy(source, SNAPSHOT_DIR / source.name)
        entries[source.name] = {"model_key": key, "source": str(source), "sha256": copy["sha256"],
                                "size_bytes": source.stat().st_size, "action": copy["action"]}
    sums = "".join(f"{e['sha256']}  {name}\n" for name, e in sorted(entries.items()))
    sums_path = SNAPSHOT_DIR / "SHA256SUMS"
    manifest_path = SNAPSHOT_DIR / "snapshot_manifest.json"
    if sums_path.exists():
        require(sums_path.read_text(encoding="utf-8") == sums, "SHA256SUMS disagrees with snapshot hashes.")
    else:
        sums_path.write_text(sums, encoding="utf-8", newline="\n")
    make_read_only(sums_path)
    freeze_manifest(manifest_path, {
        "purpose": "Read-only copies of the authoritative TRDP1 RFEM scripts. Never edit.",
        "created_utc": utc_now(),
        "files": {name: {k: v for k, v in e.items() if k != "action"} for name, e in entries.items()},
    }, ["files"])
    return {"files": entries, "sha256sums": str(sums_path), "manifest": str(manifest_path)}


# ── source manifest ─────────────────────────────────────────────────────────
def file_entry(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "exists": False}
    entry = {"path": str(path), "exists": True, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    if path.suffix in {".py", ".md", ".json", ".csv", ".txt", ".tsv", ".bat"}:
        with path.open("rb") as stream:
            entry["line_count"] = sum(1 for _ in stream)
    return entry


def py_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.py"))


def model_entries() -> dict:
    from huggingface_hub.constants import HF_HUB_CACHE

    out = {}
    for key, spec in MODELS.items():
        repo = spec["name_or_path"]
        cache = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
        main_ref = (cache / "refs" / "main").read_text().strip()
        snapshot = cache / "snapshots" / main_ref
        other_refs = {str(p.relative_to(cache / "refs")).replace("\\", "/"): p.read_text().strip()
                      for p in (cache / "refs").rglob("*") if p.is_file() and p.name != "main"}
        out[key] = {
            "name_or_path": repo,
            "cache_dir": str(cache),
            "resolved_revision": main_ref,
            "snapshot_dir": str(snapshot),
            "snapshot_files": {p.name: file_entry(p) for p in sorted(snapshot.iterdir()) if p.is_file()},
            "other_cached_refs_not_used": other_refs,
            "weights_file_used": "pytorch_model.bin (refs/main snapshot has no model.safetensors)",
        }
    return out


def build_source_manifest(sent_summary: dict, img_summary: dict, snapshot: dict) -> dict:
    text_metrics_src = py_files(TEXT_METRICS_DIR / "src")
    vision_metrics_src = py_files(VISION_METRICS_DIR / "src")
    return {
        "manifest_type": "SOURCE_MANIFEST",
        "created_utc": utc_now(),
        "baseline_mode": BASELINE_MODE,
        "k_values": K_VALUES,
        "rfem_sources": {
            "authoritative_scripts": {k: file_entry(p) for k, p in TRDP1_SCRIPTS.items()},
            "context_document": file_entry(TRDP1_CONTEXT),
            "snapshot_dir": str(SNAPSHOT_DIR),
            "snapshot_sha256sums": snapshot["sha256sums"],
            "excluded_non_primary_scripts": [
                str(TRDP1_SCRIPTS["bert"].parent / n) for n in
                ("rfem_bert_sink_aware.py", "rfem_bert_grad_weighted.py", "rfem_clip_text_sink_aware.py",
                 "rfem_clip_vision_sink_aware.py")
            ],
        },
        "input_manifests": {
            "sentences": {**file_entry(EVALUATION_CSV),
                          **{k: sent_summary[k] for k in ("rows", "class_counts", "first_id", "last_id",
                                                          "sentence_order_sha256", "all_checks_passed")}},
            "sentences_source_manifest": file_entry(TEXT_SHAP_DIR / "data" / "dataset_manifest.json"),
            "images": {**file_entry(IMAGES_CSV),
                       **{k: img_summary[k] for k in ("rows", "first_id", "last_id", "image_order_sha256",
                                                      "image_content_sha256", "images_base_dir",
                                                      "all_checks_passed")}},
        },
        "metric_implementations": {
            "text_shap_experiment": {
                "config": file_entry(TEXT_SHAP_DIR / "config.json"),
                "src": {p.name: file_entry(p) for p in py_files(TEXT_SHAP_DIR / "src")},
                "role": "whole-word masker (whole_word_masker.py), backends (bert_backend.py, clip_backend.py), "
                        "per-sentence deletion AOPC (faithfulness.py), frozen CLIP prompt ensemble (config.json)",
            },
            "text_faithfulness_metrics": {
                "config": file_entry(TEXT_METRICS_DIR / "config.json"),
                "src": {p.name: file_entry(p) for p in text_metrics_src},
                "role": "comprehensiveness, sufficiency, deletion AOPC, SST lexical-proxy rationale P/R/F1 "
                        "(metrics_core.py, rationale_reference.py, run_metrics.py)",
            },
            "sst_lexical_proxy_reference_data": {
                "dictionary": file_entry(SST_DIR / "original" / "dictionary.txt"),
                "sentiment_labels": file_entry(SST_DIR / "original" / "sentiment_labels.txt"),
                "sst2_dev": file_entry(SST_DIR / "dev.tsv"),
            },
            "vision_shap_experiment": {
                "config": file_entry(VISION_SHAP_DIR / "config.json"),
                "src": {p.name: file_entry(p) for p in py_files(VISION_SHAP_DIR / "src")},
                "role": "CLIP image preprocessing, box blur / patch masking (model_wrapper.py, patch_aggregation.py, "
                        "evaluate_faithfulness.py)",
            },
            "vision_faithfulness_metrics": {
                "config": file_entry(VISION_METRICS_DIR / "config.json"),
                "src": {p.name: file_entry(p) for p in vision_metrics_src},
                "pointing_game_boxes": file_entry(VISION_METRICS_DIR / "annotations" / "pointing_game_boxes.csv"),
                "pointing_game_boxes_sha256_file": file_entry(VISION_METRICS_DIR / "annotations" /
                                                              "pointing_game_boxes.sha256"),
                "role": "deletion/insertion AUC, AOPC, pointing game 15 px and strict 0 px (vision_metrics.py, "
                        "pointing_geometry.py, run_vision_metrics.py)",
            },
        },
        "shap_reference_results": {
            "text_per_sentence_metrics": file_entry(TEXT_METRICS_DIR / "outputs" / "per_sentence_metrics.csv"),
            "text_comparison_table": file_entry(TEXT_METRICS_DIR / "outputs" / "comparison_table.csv"),
            "text_metric_checks": file_entry(TEXT_METRICS_DIR / "outputs" / "checks.json"),
            "bert_shap_records": file_entry(TEXT_SHAP_DIR / "outputs" / "checkpoints" / "bert_shap_records.jsonl"),
            "clip_shap_records": file_entry(TEXT_SHAP_DIR / "outputs" / "checkpoints" / "clip_shap_records.jsonl"),
            "vision_per_image_metrics": file_entry(VISION_METRICS_DIR / "outputs" / "per_image_metrics.csv"),
            "vision_curve_points": file_entry(VISION_METRICS_DIR / "outputs" / "curve_points.csv"),
            "vision_summary_table": file_entry(VISION_METRICS_DIR / "outputs" / "summary_table.csv"),
            "vision_metric_checks": file_entry(VISION_METRICS_DIR / "outputs" / "checks.json"),
        },
        "models": model_entries(),
    }


def write_experiment_configs(source_manifest: dict) -> dict:
    """Per-experiment frozen RFEM configuration derived from SPEC_LOCK.json (written once, verified on rerun)."""
    spec_path = ROOT / "SPEC_LOCK.json"
    spec = read_json(spec_path)
    models = source_manifest["models"]
    out = {}
    for key, exp_dir in EXPERIMENTS.items():
        adapter = spec["adapters"][key]
        model = models["bert" if key == "bert" else "clip"]
        script = TRDP1_SCRIPTS[key]
        data_file = "data/images.csv" if key == "clip_vision" else "data/evaluation_500.csv"
        config = {
            "experiment": exp_dir.name,
            "created_utc": utc_now(),
            "baseline_mode": BASELINE_MODE,
            "k_values": K_VALUES,
            "k_selection": spec["k_selection"],
            "adapter": key,
            "filter_behavior": adapter["filter_behavior"],
            "stats_region": adapter["stats_region"],
            "readout": adapter["readout"],
            "layers": adapter["layers"],
            "heads": adapter["heads"],
            "model": {"name_or_path": model["name_or_path"], "revision": model["resolved_revision"],
                      "local_files_only": True, "attn_implementation": "eager", "frozen": True},
            "trdp1_reference": {"script": str(script), "snapshot": f"references/trdp1_snapshot/{script.name}",
                                "sha256": sha256_file(script)},
            "spec_lock": {"path": "SPEC_LOCK.json", "sha256": sha256_file(spec_path)},
            "input": {"local_copy": data_file, "sha256": sha256_file(exp_dir / data_file),
                      "manifest": "data/input_manifest.json"},
            "tie_breaking": spec["common"]["tie_breaking"],
            "empty_map": spec["common"]["empty_map"],
            "numerics": {"dtype": "float32", "reference_device": "cpu", "gpu_allow_tf32": False},
            "checkpoint_interval": 25,
        }
        path = exp_dir / "config" / "experiment_config.json"
        action = freeze_manifest(path, config, ["baseline_mode", "k_values", "adapter", "filter_behavior",
                                                "stats_region", "model", "trdp1_reference", "input"])
        out[key] = {"path": str(path), "action": action}
    return out


def main() -> int:
    created = scaffold()
    sent_summary = validate_sentences(EVALUATION_CSV)
    img_summary, per_image = validate_images(IMAGES_CSV)
    require(sent_summary["all_checks_passed"], f"Sentence manifest failed: {sent_summary['checks']}")
    require(img_summary["all_checks_passed"], f"Image manifest failed: {img_summary['checks']}")

    text_frozen = freeze_text_inputs(sent_summary)
    vision_frozen = freeze_vision_inputs(img_summary, per_image)
    snapshot = snapshot_trdp1()

    manifest = build_source_manifest(sent_summary, img_summary, snapshot)
    manifest["spec_lock"] = file_entry(ROOT / "SPEC_LOCK.json")
    write_json(ROOT / "SOURCE_MANIFEST.json", manifest)
    configs = write_experiment_configs(manifest)

    report = {
        "experiment_configs": configs,
        "created_utc": utc_now(),
        "created_directories": created,
        "sentence_validation": sent_summary,
        "image_validation": img_summary,
        "text_frozen_inputs": text_frozen,
        "vision_frozen_inputs": vision_frozen,
        "trdp1_snapshot": snapshot,
    }
    write_json(ROOT / "shared" / "reports" / "prompt01_freeze_report.json", report)
    print(f"sentences: {sent_summary['rows']} rows {sent_summary['class_counts']} sha256={sent_summary['sha256']}")
    print(f"images:    {img_summary['rows']} rows, files verified={sum(i['sha256_verified'] for i in per_image)} "
          f"sha256={img_summary['sha256']}")
    for name, e in snapshot["files"].items():
        print(f"snapshot:  {name} {e['sha256']} ({e['action']})")
    print("freeze OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
