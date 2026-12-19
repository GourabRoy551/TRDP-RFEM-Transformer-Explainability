"""Resumable CLIP Text RFEM generator (literal_trdp1: causal lower-triangle K-sigma, value-preserving filter).

Per sentence: one CLIPTextModel forward pass (TRDP1 tokenization: pad to 77, true EOS = argmax(input_ids), trim to
eos_pos + 1), one per-head rollout, and the EOS-row readout for every K. Zero-shot NEG/POS similarities and the
decision margin come from the completed SHAP experiment's own frozen scorer (prompt-ensemble prototypes); RFEM
itself is attention-only and target-independent. BPE scores are summed into the SHAP whole-word units.

Records are written atomically per sentence; a checkpoint (progress + consolidated CSVs) every 25 new records;
failures become explicit failure records; reruns resume and refuse records produced with other settings.

Examples (from clip_text_rfem_500/):
    & '__RFEM_PYTHON__' src\\generate.py --set evaluation --ids-file config/smoke_set.json --out outputs/values/smoke/evaluation
    & '__RFEM_PYTHON__' src\\generate.py --set regression --out outputs/values/smoke/regression_S1_S10
"""

from __future__ import annotations

import argparse
import ast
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

sys.dont_write_bytecode = True  # importing the SHAP backend must never write into its folder

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
SHAP_SRC = ROOT.parent / "bert_clip_partition_shap_500" / "src"
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(SHAP_SRC))

import shap  # noqa: F401,E402  (the SHAP project imports shap before torch/CUDA)
import torch  # noqa: E402

import attention_extraction as ex  # noqa: E402
import rfem_core as core  # noqa: E402
from p01_paths import SNAPSHOT_DIR, read_json, sha256_file, sha256_text, utc_now, write_json  # noqa: E402
from text_word_units import MASKER_PATH, map_token_indices, masker_version, split_units, word_scores_from_tokens  # noqa: E402
from clip_backend import create_clip_scorer, prompt_family, verify_prompt_source  # noqa: E402
from io_utils import load_config  # noqa: E402
from model_outputs import predict_label  # noqa: E402

SCHEMA_VERSION = "clip_text_rfem_record_v1"
ADAPTER = "clip_text"
PRIMARY = "literal_trdp1"
VARIANTS = (PRIMARY,)
BOS, EOS = "<|startoftext|>", "<|endoftext|>"
CTX = 77
VOLATILE_KEYS = ("runtime", "created_utc")


class RecordError(RuntimeError):
    """A sentence violated a generation invariant; it becomes a failure record."""


# ── configuration ───────────────────────────────────────────────────────────
def load_settings(device: str = "cpu") -> dict:
    config = read_json(EXP / "config" / "experiment_config.json")
    shap_config = load_config()
    if config["baseline_mode"] != PRIMARY or config["filter_behavior"] != "value_preserving_causal":
        raise RuntimeError("frozen CLIP Text config is not literal_trdp1 / value_preserving_causal")
    if config["k_values"] != list(core.K_VALUES):
        raise RuntimeError("K values differ from the shared core")
    prompts = prompt_family(shap_config)
    code = {name: sha256_file(path) for name, path in {
        "rfem_core.py": ROOT / "shared" / "src" / "rfem_core.py",
        "attention_extraction.py": ROOT / "shared" / "src" / "attention_extraction.py",
        "text_word_units.py": ROOT / "shared" / "src" / "text_word_units.py",
        "generate.py": EXP / "src" / "generate.py",
        "shap_whole_word_masker.py": MASKER_PATH,
        "shap_clip_backend.py": SHAP_SRC / "clip_backend.py",
        "shap_model_outputs.py": SHAP_SRC / "model_outputs.py",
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
        "scorer": {"source": "bert_clip_partition_shap_500/src/clip_backend.create_clip_scorer",
                   "prompt_family": shap_config["models"]["clip"]["prompt_family"],
                   "prompts_sha256": sha256_text(json.dumps(prompts, sort_keys=True)),
                   "max_length": int(shap_config["models"]["clip"]["max_length"]),
                   "shap_config_sha256": sha256_file(SHAP_SRC.parent / "config.json")},
        "device": device,
        "dtype": "float32",
        "masker_version": masker_version(),
        "spec_lock_sha256": sha256_file(ROOT / "SPEC_LOCK.json"),
        "input_sha256": config["input"]["sha256"],
        "code_sha256": code,
        "checkpoint_interval": int(config.get("checkpoint_interval", 25)),
    }
    settings["signature"] = sha256_text(json.dumps(settings, sort_keys=True))
    return settings


# ── inputs ──────────────────────────────────────────────────────────────────
def evaluation_rows(ids: Sequence[str] | None = None) -> list[dict]:
    path = EXP / "data" / "evaluation_500.csv"
    if sha256_file(path) != read_json(EXP / "data" / "input_manifest.json")["sha256"]:
        raise RuntimeError("frozen evaluation_500.csv hash mismatch")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [{**row, "row_index": i} for i, row in enumerate(csv.DictReader(stream))]
    if ids is None:
        return rows
    known = {row["sentence_id"] for row in rows}
    missing = [i for i in ids if i not in known]
    if missing:
        raise KeyError(f"unknown sentence ids {missing}")
    wanted = set(ids)
    return [row for row in rows if row["sentence_id"] in wanted]


def regression_rows() -> list[dict]:
    """TRDP1 S1-S10 from the read-only CLIP snapshot (never part of the 500-row metrics)."""
    tree = ast.parse((SNAPSHOT_DIR / "rfem_clip_pipeline.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "sentences" for t in node.targets):
            items = ast.literal_eval(node.value)
            return [{"row_index": i, "sentence_id": sid, "text": text, "gold_label": label,
                     "text_sha256": sha256_text(text)} for i, (sid, text, label) in enumerate(items)]
    raise RuntimeError("TRDP1 sentences list not found")


# ── models ──────────────────────────────────────────────────────────────────
def load_models(settings: dict) -> dict:
    tokenizer, text_model = ex.load_clip_text(settings["device"])
    scorer, info = create_clip_scorer(load_config(), torch.device(settings["device"]))
    return {"tokenizer": tokenizer, "text_model": text_model, "scorer": scorer, "scorer_info": info}


# ── one sentence ────────────────────────────────────────────────────────────
def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def eos_checks(tokenizer, text: str, row: dict, T: int) -> dict:
    enc = tokenizer(text, padding="max_length", max_length=CTX)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    eos_pos = ids.index(eos_id)
    checks = {
        "bos_first": ids[0] == tokenizer.bos_token_id,
        "eos_is_first_eos_and_argmax": eos_pos == max(range(CTX), key=lambda i: (ids[i], -i)) == T - 1,
        "no_eos_before_true_eos": eos_id not in ids[:eos_pos],
        "padding_after_eos_only_pad": all(i == pad_id for i in ids[eos_pos + 1:]),
        "attention_mask_counts_real_tokens": sum(mask) == T and all(mask[:T]) and not any(mask[T:]),
        "length_matches_manifest": ("clip_bpe_token_count" not in row) or int(row["clip_bpe_token_count"]) == T,
        "not_truncated": T < CTX or ids[-1] == eos_id,
    }
    if not all(checks.values()):
        raise RecordError(f"EOS/padding check failed: {[k for k, v in checks.items() if not v]}")
    return {"eos_pos": T - 1, "T": T, "padded_length": CTX, "padding_removed": CTX - T, "pad_token_id": pad_id,
            "eos_token_id": eos_id, "checks": checks}


def _upper_max(t: torch.Tensor) -> float:
    T = t.shape[-1]
    upper = ~torch.tril(torch.ones(T, T, dtype=torch.bool, device=t.device))
    return float(t[..., upper].abs().max()) if T > 1 else 0.0


def _variant_block(kresults: dict, filter_behavior: str, unit_of_token, units, content, T: int) -> dict:
    per_k = {}
    internal = list(range(1, T - 1))
    for k, kr in kresults.items():
        token_scores = [float(x) for x in kr.readout.tolist()]
        if not _finite(token_scores):
            raise RecordError(f"non-finite readout at K={k}")
        word_scores = word_scores_from_tokens(token_scores, unit_of_token, len(units))
        diag = core.score_diagnostics(word_scores, content)
        token_diag = core.score_diagnostics(token_scores, internal)
        per_k[repr(k)] = {
            "k": k,
            "means": [float(x) for x in kr.means], "stds": [float(x) for x in kr.stds],
            "thresholds": [float(x) for x in kr.thresholds],
            "kept_per_head": kr.kept_per_head, "readout_row_kept_per_head": kr.readout_row_kept_per_head,
            "lower_triangle_entries": T * (T + 1) // 2,
            "token_scores": token_scores,
            "word_scores": word_scores,
            "content_ranking": core.stable_rank(word_scores, content),
            "word_diagnostics": diag,
            "retained_word_fraction": diag["nonzero_fraction"],
            "is_empty": diag["is_empty"],
            "ranking_is_meaningful": not diag["is_empty"],
            "token_diagnostics": {"n_internal_tokens": token_diag["n_units"],
                                  "n_nonzero_internal_tokens": token_diag["n_nonzero"],
                                  "n_tied_internal_tokens": token_diag["n_tied_units"]},
            "bos_score": token_scores[0], "eos_score": token_scores[T - 1],
            "bos_sink_mass_fraction": core.column_mass_fraction(kr.readout, 0),
            "eos_self_mass_fraction": core.column_mass_fraction(kr.readout, T - 1),
            "upper_triangle_max_abs": {"filtered": _upper_max(kr.filtered), "aggregated": _upper_max(kr.aggregated)},
        }
    return {"filter_behavior": filter_behavior, "per_k": per_k}


def build_record(row: dict, models: dict, settings: dict) -> dict:
    t0 = time.perf_counter()
    text = row["text"]
    if sha256_text(text) != row["text_sha256"]:
        raise RecordError("text hash mismatch")
    tokenizer, text_model = models["tokenizer"], models["text_model"]
    out = ex.clip_text_attentions(tokenizer, text_model, text)
    t1 = time.perf_counter()

    tokens, attentions, eos_pos = out["tokens"], out["attentions"], out["eos_pos"]
    T = len(tokens)
    if len(attentions) != 12 or any(a.shape != (1, 8, T, T) for a in attentions):
        raise RecordError("attention shape is not 12 layers x 8 heads x T x T")
    if not all(torch.isfinite(a).all() for a in attentions):
        raise RecordError("non-finite attention")
    eos = eos_checks(tokenizer, text, row, T)
    if tokens[0] != BOS or tokens[-1] != EOS or eos_pos != T - 1:
        raise RecordError("BOS/EOS layout differs after trimming")
    attention_upper = max(_upper_max(a) for a in attentions)
    if attention_upper != 0.0:
        raise RecordError(f"causal mask violated in attention ({attention_upper})")
    units = split_units(text)
    mapping = map_token_indices(tokenizer, text, units)
    if tokens[1:-1] != mapping["internal_tokens"]:
        raise RecordError("internal tokens differ from the mapping encoding")
    if mapping["unassigned_tokens"] or mapping["units_without_tokens"]:
        raise RecordError(f"word reconstruction failed: unassigned={mapping['unassigned_tokens']} "
                          f"empty units={mapping['units_without_tokens']}")
    unit_of_token = [-1] + mapping["unit_of_internal_token"] + [-1]
    content = [u.index for u in units if u.is_content]
    t2 = time.perf_counter()

    result = core.compute_rfem(attentions, adapter=ADAPTER, filter_behavior=settings["primary_filter_behavior"],
                               k_values=settings["k_values"], eos_pos=eos_pos, with_standard_rollout=True)
    if not torch.isfinite(result.head_rollouts).all():
        raise RecordError("non-finite rollout")
    rollout_upper = _upper_max(result.head_rollouts)
    variants = {PRIMARY: _variant_block(result.per_k, settings["primary_filter_behavior"], unit_of_token, units,
                                        content, T)}
    for block in variants[PRIMARY]["per_k"].values():
        if any(v != 0.0 for v in block["upper_triangle_max_abs"].values()):
            raise RecordError("causal structural zeros not preserved after filtering")
    t3 = time.perf_counter()

    scores = models["scorer"]([text])[0]
    neg, pos, margin = (float(x) for x in scores)
    if not _finite((neg, pos, margin)):
        raise RecordError("non-finite similarity")
    prediction = predict_label(margin)
    t4 = time.perf_counter()
    return {
        "schema_version": SCHEMA_VERSION,
        "settings_signature": settings["signature"],
        "row_index": int(row["row_index"]),
        "sentence_id": row["sentence_id"],
        "text": text,
        "text_sha256": row["text_sha256"],
        "gold_label": row["gold_label"],
        "model_output": {"neg_similarity": neg, "pos_similarity": pos, "margin": margin, "prediction": prediction,
                         "correct": int(prediction == row["gold_label"]), "near_zero_margin": abs(margin) < 1e-3},
        "tokens": tokens,
        "input_ids": out["input_ids"],
        "unit_of_token": unit_of_token,
        "eos": eos,
        "units": {
            "words": [u.text for u in units], "is_content": [int(u.is_content) for u in units],
            "unit_kinds": [u.kind for u in units], "starts": [u.start for u in units],
            "ends": [u.end for u in units], "tokens_per_unit": mapping["tokens_per_unit"],
            "n_units": len(units), "n_content_units": len(content),
            "multi_piece_units": sum(len(p) > 1 for p in mapping["tokens_per_unit"]),
            "unassigned_tokens": mapping["unassigned_tokens"],
            "tokens_spanning_multiple_units": mapping["tokens_spanning_multiple_units"],
        },
        "attention": {"layers": len(attentions), "heads": int(attentions[0].shape[1]), "T": T,
                      "attn_implementation": text_model.config._attn_implementation,
                      "upper_triangle_max_abs": attention_upper, "rollout_upper_triangle_max_abs": rollout_upper},
        "rfem": {
            "head_weights": [float(w) for w in result.weights],
            "sum_head_weights": float(result.weights.sum()),
            "prefilter_bos_self_per_head": [float(x) for x in result.head_rollouts[:, 0, 0]],
            "prefilter_eos_row_bos_mass_per_head": [float(x) for x in result.head_rollouts[:, eos_pos, 0]],
            "prefilter_eos_row_eos_self_per_head": [float(x) for x in result.head_rollouts[:, eos_pos, eos_pos]],
            "standard_rollout_eos_row": [float(x) for x in result.standard_rollout[eos_pos]],
            "variants": variants,
        },
        "runtime": {"forward_s": t1 - t0, "checks_mapping_s": t2 - t1, "rfem_s": t3 - t2, "scoring_s": t4 - t3,
                    "total_s": t4 - t0, "device": settings["device"]},
        "created_utc": utc_now(),
    }


# ── run loop with resume / checkpoints / failures ───────────────────────────
def load_valid_record(path: Path, row: dict, settings: dict) -> dict:
    record = read_json(path)
    if record.get("settings_signature") != settings["signature"]:
        raise RuntimeError(f"{path} was produced with different settings; refusing to mix results "
                           f"(move the output folder away to start a new run)")
    if record["sentence_id"] != row["sentence_id"] or record["text_sha256"] != row["text_sha256"]:
        raise RuntimeError(f"{path} does not belong to {row['sentence_id']}")
    return record


def run(rows: list[dict], out_dir: Path, settings: dict, *, tag: str, limit: int | None = None,
        fail_ids: Sequence[str] = (), logger: logging.Logger | None = None, models: dict | None = None) -> dict:
    logger = logger or logging.getLogger("clip_text_rfem")
    records_dir, failures_dir = out_dir / "records", out_dir / "failures"
    records_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run_settings.json", settings)
    progress_path = out_dir / "progress.json"

    done, todo = [], []
    for row in rows:
        path = records_dir / f"{row['sentence_id']}.json"
        if path.exists():
            load_valid_record(path, row, settings)
            done.append(row["sentence_id"])
        else:
            todo.append(row)
    resumed_from = len(done)
    logger.info("[%s] %d rows: %d already complete, %d to process", tag, len(rows), resumed_from, len(todo))

    models = models or load_models(settings)
    new, failed = 0, []
    started = time.perf_counter()
    for row in todo:
        if limit is not None and new + len(failed) >= limit:
            break
        sid = row["sentence_id"]
        try:
            if sid in fail_ids:
                raise RecordError("injected failure (test)")
            record = build_record(row, models, settings)
            write_json(records_dir / f"{sid}.json", record)
            stale = failures_dir / f"{sid}.json"
            if stale.exists():
                stale.unlink()
            done.append(sid)
            new += 1
            logger.info("[%s] %s ok (T=%d, margin=%+.2e, %.3fs)", tag, sid, record["attention"]["T"],
                        record["model_output"]["margin"], record["runtime"]["total_s"])
        except Exception as exc:
            failed.append(sid)
            write_json(failures_dir / f"{sid}.json", {
                "sentence_id": sid, "row_index": row["row_index"], "settings_signature": settings["signature"],
                "error": repr(exc), "traceback": traceback.format_exc(), "created_utc": utc_now()})
            logger.error("[%s] %s FAILED: %r", tag, sid, exc)
        if (new + len(failed)) and (new + len(failed)) % settings["checkpoint_interval"] == 0:
            checkpoint(rows, out_dir, settings, progress_path, tag, resumed_from, started, final=False)
    return checkpoint(rows, out_dir, settings, progress_path, tag, resumed_from, started, final=True)


def checkpoint(rows, out_dir, settings, progress_path, tag, resumed_from, started, final: bool) -> dict:
    complete = [r["sentence_id"] for r in rows if (out_dir / "records" / f"{r['sentence_id']}.json").exists()]
    failures = sorted(p.stem for p in (out_dir / "failures").glob("*.json"))
    consolidate(rows, out_dir)
    progress = {
        "tag": tag, "settings_signature": settings["signature"], "updated_utc": utc_now(),
        "rows": len(rows), "complete": len(complete), "failures": failures,
        "missing": [r["sentence_id"] for r in rows if r["sentence_id"] not in set(complete)],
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
    records = [read_json(out_dir / "records" / f"{r['sentence_id']}.json") for r in rows
               if (out_dir / "records" / f"{r['sentence_id']}.json").exists()]
    sentence, words, tokens, heads = [], [], [], []
    for rec in records:
        mo, units, rf = rec["model_output"], rec["units"], rec["rfem"]
        bos_pre = sum(rf["prefilter_eos_row_bos_mass_per_head"]) / len(rf["prefilter_eos_row_bos_mass_per_head"])
        for variant, block in rf["variants"].items():
            for key, e in block["per_k"].items():
                d = e["word_diagnostics"]
                sentence.append([rec["row_index"], rec["sentence_id"], rec["gold_label"], mo["prediction"],
                                 mo["correct"], repr(mo["neg_similarity"]), repr(mo["pos_similarity"]),
                                 repr(mo["margin"]), int(mo["near_zero_margin"]), variant, block["filter_behavior"],
                                 e["k"], rec["attention"]["T"], rec["eos"]["padding_removed"], units["n_units"],
                                 units["n_content_units"], d["n_nonzero"], repr(e["retained_word_fraction"]),
                                 int(e["is_empty"]), d["n_tie_groups"], d["n_tied_units"], d["n_nonzero_tied_units"],
                                 int(d["has_ties"]), e["token_diagnostics"]["n_nonzero_internal_tokens"],
                                 repr(e["bos_score"]), repr(e["eos_score"]), repr(e["bos_sink_mass_fraction"]),
                                 repr(e["eos_self_mass_fraction"]), repr(bos_pre), repr(d["max_score"]),
                                 repr(rf["sum_head_weights"]), repr(rec["runtime"]["total_s"])])
                rank = {unit: r + 1 for r, unit in enumerate(e["content_ranking"])}
                for u, word in enumerate(units["words"]):
                    words.append([rec["row_index"], rec["sentence_id"], variant, e["k"], u, word,
                                  units["is_content"][u], units["unit_kinds"][u], len(units["tokens_per_unit"][u]),
                                  repr(e["word_scores"][u]), rank.get(u, ""), int(e["is_empty"])])
                for t, tok in enumerate(rec["tokens"]):
                    tokens.append([rec["row_index"], rec["sentence_id"], variant, e["k"], t, tok,
                                   rec["unit_of_token"][t], repr(e["token_scores"][t])])
                for h in range(len(rf["head_weights"])):
                    heads.append([rec["row_index"], rec["sentence_id"], variant, e["k"], h, repr(e["means"][h]),
                                  repr(e["stds"][h]), repr(e["thresholds"][h]), repr(rf["head_weights"][h]),
                                  e["kept_per_head"][h], e["readout_row_kept_per_head"][h],
                                  repr(rf["prefilter_eos_row_bos_mass_per_head"][h]),
                                  repr(rf["prefilter_eos_row_eos_self_per_head"][h])])
    _write_csv(out_dir / "sentence_level.csv",
               ["row_index", "sentence_id", "gold_label", "prediction", "correct", "neg_similarity", "pos_similarity",
                "margin", "near_zero_margin", "variant", "filter_behavior", "k", "n_tokens", "padding_removed",
                "n_units", "n_content_units", "n_nonzero_content_words", "retained_word_fraction", "is_empty",
                "n_tie_groups", "n_tied_units", "n_nonzero_tied_units", "has_ties", "n_nonzero_internal_tokens",
                "bos_score", "eos_score", "bos_sink_mass_fraction", "eos_self_mass_fraction",
                "prefilter_eos_row_bos_mass_mean", "max_word_score", "sum_head_weights", "runtime_total_s"], sentence)
    _write_csv(out_dir / "word_level.csv",
               ["row_index", "sentence_id", "variant", "k", "unit_index", "word", "is_content", "unit_kind",
                "n_pieces", "score", "content_rank", "map_is_empty"], words)
    _write_csv(out_dir / "token_level.csv",
               ["row_index", "sentence_id", "variant", "k", "token_index", "token", "unit_index", "score"], tokens)
    _write_csv(out_dir / "head_level.csv",
               ["row_index", "sentence_id", "variant", "k", "head", "mean", "std", "threshold", "weight", "kept",
                "readout_row_kept", "prefilter_eos_row_bos_mass", "prefilter_eos_row_eos_self"], heads)
    failures = sorted((out_dir / "failures").glob("*.json"))
    _write_csv(out_dir / "failures.csv", ["sentence_id", "row_index", "error", "created_utc"],
               [[f["sentence_id"], f["row_index"], f["error"], f["created_utc"]] for f in map(read_json, failures)])


# ── CLI ─────────────────────────────────────────────────────────────────────
def make_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"clip_text_rfem.{log_path.stem}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=["evaluation", "regression"], required=True)
    parser.add_argument("--out", required=True, help="output folder, relative to clip_text_rfem_500/")
    parser.add_argument("--ids", help="comma-separated sentence ids (evaluation set only)")
    parser.add_argument("--ids-file", help="JSON file with an 'ids' list (evaluation set only)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-name", help="log file stem (default derived from --out)")
    args = parser.parse_args(argv)
    ids = args.ids.split(",") if args.ids else (read_json(EXP / args.ids_file)["ids"] if args.ids_file else None)
    rows = regression_rows() if args.set == "regression" else evaluation_rows(ids)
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
