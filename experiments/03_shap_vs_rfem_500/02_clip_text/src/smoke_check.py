"""Prompt 05 smoke gates for CLIP Text RFEM; writes outputs/values/smoke/smoke_checks.json.

Expects the smoke outputs produced by:
    generate.py --set evaluation --ids-file config/smoke_set.json --out outputs/values/smoke/evaluation
    generate.py --set regression --out outputs/values/smoke/regression_S1_S10
Determinism, resume and failure-record tests run in throwaway folders under ../tmp/ that are removed afterwards.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP / "src"))

from generate import (PRIMARY, VOLATILE_KEYS, evaluation_rows, load_models, load_settings,  # noqa: E402
                      regression_rows, run)
from clip_backend import verify_prompt_source  # noqa: E402
from io_utils import load_config  # noqa: E402
from p01_paths import TEXT_SHAP_DIR, read_json, sha256_text, utc_now, write_json  # noqa: E402

SMOKE = EXP / "outputs" / "values" / "smoke"
FIXTURES = ROOT / "shared" / "tests" / "fixtures"
TOLERANCE = read_json(TEXT_SHAP_DIR / "config.json")["tolerances"]["batch_parity"]["clip"]  # 1e-5
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def load_records(folder: Path, rows: list[dict]) -> list[dict]:
    return [read_json(folder / "records" / f"{r['sentence_id']}.json") for r in rows]


def strip_volatile(record: dict) -> dict:
    record = copy.deepcopy(record)
    for key in VOLATILE_KEYS:
        record.pop(key, None)
    return record


def shap_references() -> tuple[dict, dict, dict]:
    with (TEXT_SHAP_DIR / "outputs" / "values" / "model_scores.csv").open(encoding="utf-8") as stream:
        scores = {r["sentence_id"]: r for r in csv.DictReader(stream) if r["model"] == "clip"}
    records = {}
    with (TEXT_SHAP_DIR / "outputs" / "checkpoints" / "clip_shap_records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            records[rec["sentence_id"]] = rec
    checks = read_json(TEXT_SHAP_DIR / "outputs" / "checkpoints" / "model_checks.json")["models"]["clip"]
    return scores, records, checks


def check_records(records, rows, settings, tokenizer, failures, label) -> None:
    def fail(msg):
        failures.setdefault(label, []).append(msg)

    if [r["sentence_id"] for r in records] != [r["sentence_id"] for r in rows]:
        fail("record order differs from input order")
    for rec, row in zip(records, rows):
        sid, T = rec["sentence_id"], rec["attention"]["T"]
        if rec["text"] != row["text"] or rec["text_sha256"] != sha256_text(row["text"]) or rec["row_index"] != row["row_index"]:
            fail(f"{sid}: id/text/row not preserved")
        if rec["settings_signature"] != settings["signature"]:
            fail(f"{sid}: settings signature mismatch")
        att = rec["attention"]
        if (att["layers"], att["heads"], att["attn_implementation"]) != (12, 8, "eager"):
            fail(f"{sid}: attention is not 12x8 eager")
        # causal structure: upper triangle exactly zero everywhere
        uppers = [att["upper_triangle_max_abs"], att["rollout_upper_triangle_max_abs"]]
        for key in K_KEYS:
            uppers += list(rec["rfem"]["variants"][PRIMARY]["per_k"][key]["upper_triangle_max_abs"].values())
        if any(u != 0.0 for u in uppers):
            fail(f"{sid}: causal upper triangle not exactly zero")
        # EOS selection and padding removal, re-derived independently from the tokenizer
        enc = tokenizer(row["text"], padding="max_length", max_length=77)
        ids = enc["input_ids"]
        first_eos = ids.index(tokenizer.eos_token_id)
        n_internal = len(tokenizer(row["text"], add_special_tokens=False)["input_ids"])
        if not (first_eos == T - 1 == n_internal + 1 and rec["eos"]["padding_removed"] == 77 - T
                and all(rec["eos"]["checks"].values()) and rec["tokens"][-1] == "<|endoftext|>"
                and rec["tokens"][0] == "<|startoftext|>" and len(rec["tokens"]) == T
                and rec["input_ids"] == ids[:T] and all(i == tokenizer.pad_token_id for i in ids[T:])):
            fail(f"{sid}: EOS selection / padding removal")
        if "clip_bpe_token_count" in row and int(row["clip_bpe_token_count"]) != T:
            fail(f"{sid}: trimmed length differs from the manifest token count")
        if rec["units"]["unassigned_tokens"] or any(not p for p in rec["units"]["tokens_per_unit"]):
            fail(f"{sid}: whole-word reconstruction incomplete")
        numbers = [rec["model_output"][k] for k in ("neg_similarity", "pos_similarity", "margin")] + rec["rfem"]["head_weights"]
        block = rec["rfem"]["variants"][PRIMARY]["per_k"]
        if sorted(block) != K_KEYS:
            fail(f"{sid}: missing K outputs")
            continue
        for key in K_KEYS:
            e = block[key]
            numbers += e["token_scores"] + e["word_scores"] + e["thresholds"]
            scores = np.asarray(e["word_scores"])
            content = np.flatnonzero(np.asarray(rec["units"]["is_content"]) == 1)
            if bool(np.all(scores[content] == 0)) != e["is_empty"]:
                fail(f"{sid}/K{key}: empty-map flag disagrees with word scores")
            total = sum(e["token_scores"])
            bos = e["token_scores"][0] / total if total > 0 else 0.0
            if abs(bos - e["bos_sink_mass_fraction"]) > 1e-12:
                fail(f"{sid}/K{key}: BOS-sink fraction disagrees with recomputation")
            expected = [0.0] * rec["units"]["n_units"]
            for s, u in zip(e["token_scores"], rec["unit_of_token"]):
                if u >= 0:
                    expected[u] += s
            if expected != e["word_scores"]:
                fail(f"{sid}/K{key}: word scores are not BPE sums")
            order = sorted(content.tolist(), key=lambda i: (-scores[i], i))
            if order != e["content_ranking"]:
                fail(f"{sid}/K{key}: ranking is not descending score with positional ties")
            n = len(e["thresholds"])
            if n != 8 or len(e["means"]) != 8:
                fail(f"{sid}/K{key}: per-head statistics missing")
        if not all(math.isfinite(x) for x in numbers):
            fail(f"{sid}: non-finite value")


def shap_parity(records, scores, shap_records, failures) -> dict:
    out = {"max_abs_score_diff": 0.0, "prediction_mismatches": [], "unit_mismatches": [], "min_abs_margin": None}
    margins = []
    for rec in records:
        sid, mo = rec["sentence_id"], rec["model_output"]
        ref = scores[sid]
        diff = max(abs(mo["neg_similarity"] - float(ref["neg_score"])), abs(mo["pos_similarity"] - float(ref["pos_score"])),
                   abs(mo["margin"] - float(ref["margin"])))
        out["max_abs_score_diff"] = max(out["max_abs_score_diff"], diff)
        margins.append(abs(float(ref["margin"])))
        if mo["prediction"] != ref["prediction"]:
            out["prediction_mismatches"].append(sid)
        sr, u = shap_records[sid], rec["units"]
        if (u["words"], u["is_content"], u["unit_kinds"], u["tokens_per_unit"]) != (
                sr["words"], sr["is_content"], sr["unit_kinds"], sr["tokens_per_unit"]):
            out["unit_mismatches"].append(sid)
    out["min_abs_margin"] = min(margins)
    if out["max_abs_score_diff"] > TOLERANCE or out["prediction_mismatches"] or out["unit_mismatches"]:
        failures.setdefault("shap_parity", []).append(json.dumps(out))
    return out


def scorer_parity(models, shap_checks, failures) -> dict:
    info = models["scorer_info"]
    stored = {(d["class_name"], d["prompt_index"]): d["cosine_to_prototype"] for d in shap_checks["prototype_diagnostics"]}
    mine = {(d["class_name"], d["prompt_index"]): d["cosine_to_prototype"] for d in info["prototype_diagnostics"]}
    prompt_source = verify_prompt_source(load_config())
    out = {
        "prompt_source_verification_passed": prompt_source["passed"],
        "prompt_manifest_sha256_matches": prompt_source.get("source_manifest_sha256")
        == shap_checks["prompt_source_verification"]["source_manifest_sha256"],
        "prototype_cosines_max_abs_diff": max(abs(mine[k] - stored[k]) for k in stored),
        "neg_pos_prototype_cosine_diff": abs(info["neg_pos_prototype_cosine"] - shap_checks["neg_pos_prototype_cosine"]),
        "prompts_per_class": prompt_source.get("prompts_per_class"),
    }
    if not (out["prompt_source_verification_passed"] and out["prompt_manifest_sha256_matches"]
            and out["prototype_cosines_max_abs_diff"] <= TOLERANCE and out["neg_pos_prototype_cosine_diff"] <= TOLERANCE):
        failures.setdefault("scorer_parity", []).append(json.dumps(out))
    return out


def regression_checks(records, failures) -> dict:
    out = {"fixture_exact": {}}
    for rec in records:
        fixture = FIXTURES / f"clip_text_{rec['sentence_id']}.npz"
        if not fixture.exists():
            continue
        with np.load(fixture) as data:
            block = rec["rfem"]["variants"][PRIMARY]["per_k"]
            exact = all(np.array_equal(np.asarray(block[key]["token_scores"], dtype=np.float32), data[f"k{i}_readout_row"])
                        for i, key in enumerate(K_KEYS))
            exact &= np.array_equal(np.asarray(rec["rfem"]["head_weights"], dtype=np.float32), data["weights"])
            exact &= all(np.array_equal(np.asarray(block[key]["thresholds"], dtype=np.float32), data[f"k{i}_thresholds"])
                         for i, key in enumerate(K_KEYS))
        out["fixture_exact"][rec["sentence_id"]] = bool(exact)
        if not exact:
            failures.setdefault("regression", []).append(f"{rec['sentence_id']}: differs from TRDP1 fixture")
    return out


def rerun_and_resume(rows, reference, settings, models, failures) -> dict:
    (ROOT / "tmp").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="clip_smoke_", dir=ROOT / "tmp"))
    out = {}
    try:
        run(rows, work / "rerun", settings, tag="rerun", models=models)
        rerun = load_records(work / "rerun", rows)
        out["deterministic_rerun_equal"] = [strip_volatile(a) for a in rerun] == [strip_volatile(b) for b in reference]
        first = run(rows, work / "resume", settings, tag="p1", limit=3, fail_ids=[rows[1]["sentence_id"]], models=models)
        out["interrupted_status"] = first["status"]
        failure_path = work / "resume" / "failures" / f"{rows[1]['sentence_id']}.json"
        out["failure_record_written"] = failure_path.exists()
        out["failure_record_has_traceback"] = "Traceback" in read_json(failure_path)["traceback"]
        second = run(rows, work / "resume", settings, tag="p2", models=models)
        out["resumed_from_existing_records"] = second["resumed_from_existing_records"]
        out["resume_status"] = second["status"]
        out["failure_record_cleared_after_success"] = not any((work / "resume" / "failures").iterdir())
        resumed = load_records(work / "resume", rows)
        out["resumed_equal_to_uninterrupted"] = [strip_volatile(a) for a in resumed] == [strip_volatile(b) for b in reference]
        tampered = read_json(work / "resume" / "records" / f"{rows[0]['sentence_id']}.json")
        tampered["settings_signature"] = "0" * 64
        write_json(work / "resume" / "records" / f"{rows[0]['sentence_id']}.json", tampered)
        try:
            run(rows, work / "resume", settings, tag="p3", models=models)
            out["foreign_signature_refused"] = False
        except RuntimeError:
            out["foreign_signature_refused"] = True
    finally:
        shutil.rmtree(work, ignore_errors=True)
    expected = {"deterministic_rerun_equal": True, "interrupted_status": "incomplete", "failure_record_written": True,
                "failure_record_has_traceback": True, "resumed_from_existing_records": 2, "resume_status": "complete",
                "failure_record_cleared_after_success": True, "resumed_equal_to_uninterrupted": True,
                "foreign_signature_refused": True}
    for key, value in expected.items():
        if out.get(key) != value:
            failures.setdefault("rerun_resume", []).append(f"{key}={out.get(key)!r} (expected {value!r})")
    return out


def main() -> int:
    settings = load_settings("cpu")
    smoke_ids = read_json(EXP / "config" / "smoke_set.json")["ids"]
    eval_rows, reg_rows = evaluation_rows(smoke_ids), regression_rows()
    eval_records = load_records(SMOKE / "evaluation", eval_rows)
    reg_records = load_records(SMOKE / "regression_S1_S10", reg_rows)
    scores, shap_records, shap_checks = shap_references()
    models = load_models(settings)
    failures: dict = {}

    check_records(eval_records, eval_rows, settings, models["tokenizer"], failures, "evaluation_records")
    check_records(reg_records, reg_rows, settings, models["tokenizer"], failures, "regression_records")
    parity = shap_parity(eval_records, scores, shap_records, failures)
    scorer = scorer_parity(models, shap_checks, failures)
    regression = regression_checks(reg_records, failures)
    rerun = rerun_and_resume(eval_rows, eval_records, settings, models, failures)
    for name in ("evaluation", "regression_S1_S10"):
        p = read_json(SMOKE / name / "progress.json")
        if p["status"] != "complete" or p["failures"]:
            failures.setdefault("progress", []).append(f"{name}: {p['status']} {p['failures']}")

    per_sentence = []
    for rec in eval_records + reg_records:
        block = rec["rfem"]["variants"][PRIMARY]["per_k"]
        per_sentence.append({
            "sentence_id": rec["sentence_id"], "T": rec["attention"]["T"], "padding_removed": rec["eos"]["padding_removed"],
            "gold_label": rec["gold_label"], "prediction": rec["model_output"]["prediction"],
            "margin": rec["model_output"]["margin"], "near_zero_margin": rec["model_output"]["near_zero_margin"],
            "head_weights": sorted(set(rec["rfem"]["head_weights"])),
            "prefilter_eos_row_bos_mass_mean": float(np.mean(rec["rfem"]["prefilter_eos_row_bos_mass_per_head"])),
            "nonzero_content_words_by_k": {k: block[k]["word_diagnostics"]["n_nonzero"] for k in K_KEYS},
            "empty_by_k": {k: block[k]["is_empty"] for k in K_KEYS},
            "bos_sink_mass_fraction_by_k": {k: block[k]["bos_sink_mass_fraction"] for k in K_KEYS},
            "nonzero_internal_tokens_by_k": {k: block[k]["token_diagnostics"]["n_nonzero_internal_tokens"] for k in K_KEYS},
            "runtime_s": rec["runtime"]["total_s"]})
    summary = {
        "created_utc": utc_now(), "settings_signature": settings["signature"], "smoke_ids": smoke_ids,
        "regression_ids": [r["sentence_id"] for r in reg_rows], "parity_tolerance": TOLERANCE,
        "shap_parity": parity, "scorer_parity": scorer, "regression": regression, "rerun_and_resume": rerun,
        "s1_s10_score_reference_note": "the completed SHAP project stored no CLIP scores for S1-S10; S1-S10 are checked "
                                       "against the TRDP1 golden fixtures (S1, S2, S4) and internal invariants",
        "per_sentence": per_sentence, "failures": failures, "all_checks_passed": not failures,
    }
    write_json(SMOKE / "smoke_checks.json", summary)
    print(json.dumps({k: summary[k] for k in ("shap_parity", "scorer_parity", "regression", "rerun_and_resume",
                                              "failures", "all_checks_passed")}, indent=1))
    return 0 if summary["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
