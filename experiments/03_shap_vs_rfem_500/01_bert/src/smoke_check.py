"""Prompt 03 smoke gates for BERT RFEM; writes outputs/values/smoke/smoke_checks.json.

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
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))

from generate import (PRIMARY, SENSITIVITY, VARIANTS, VOLATILE_KEYS, evaluation_rows, load_settings,  # noqa: E402
                      regression_rows, run)
from p01_paths import TEXT_SHAP_DIR, read_json, sha256_text, utc_now, write_json  # noqa: E402

SMOKE = EXP / "outputs" / "values" / "smoke"
FIXTURES = ROOT / "shared" / "tests" / "fixtures"
TOLERANCE = read_json(TEXT_SHAP_DIR / "config.json")["tolerances"]["batch_parity"]["bert"]  # 2e-5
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
        scores = {r["sentence_id"]: r for r in csv.DictReader(stream) if r["model"] == "bert"}
    shap_records = {}
    with (TEXT_SHAP_DIR / "outputs" / "checkpoints" / "bert_shap_records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            shap_records[rec["sentence_id"]] = rec
    checks = read_json(TEXT_SHAP_DIR / "outputs" / "checkpoints" / "model_checks.json")
    s1_s10 = {r["id"]: r for r in checks["models"]["bert"]["label_mapping_verification"]["rows"]}
    return scores, shap_records, s1_s10


def independent_diagnostics(word_scores, is_content) -> dict:
    scores = np.asarray(word_scores, dtype=np.float64)
    content = np.flatnonzero(np.asarray(is_content) == 1)
    values = scores[content]
    _, counts = np.unique(values, return_counts=True)
    order = content[np.lexsort((content, -values))] if content.size else content
    return {"is_empty": bool(content.size == 0 or np.all(values == 0)), "n_nonzero": int(np.count_nonzero(values)),
            "n_tied_units": int(counts[counts > 1].sum()), "ranking": order.tolist()}


def check_records(records: list[dict], rows: list[dict], settings: dict, failures: dict, label: str) -> None:
    def fail(msg):
        failures.setdefault(label, []).append(msg)

    if [r["sentence_id"] for r in records] != [r["sentence_id"] for r in rows]:
        fail("record order differs from input order")
    for rec, row in zip(records, rows):
        sid = rec["sentence_id"]
        if rec["text"] != row["text"] or rec["text_sha256"] != sha256_text(row["text"]) or rec["row_index"] != row["row_index"]:
            fail(f"{sid}: id/text/row not preserved")
        if rec["settings_signature"] != settings["signature"]:
            fail(f"{sid}: settings signature mismatch")
        att = rec["attention"]
        if (att["layers"], att["heads"], att["attn_implementation"]) != (12, 12, "eager"):
            fail(f"{sid}: attention is not 12x12 eager")
        if rec["units"]["unassigned_tokens"] or any(not p for p in rec["units"]["tokens_per_unit"]):
            fail(f"{sid}: whole-word reconstruction incomplete")
        content_tokens = [t for t, u in zip(rec["tokens"], rec["unit_of_token"])
                          if u >= 0 and rec["units"]["is_content"][u]]
        if any(u < 0 for t, u in zip(rec["tokens"], rec["unit_of_token"]) if t not in ("[CLS]", "[SEP]")):
            fail(f"{sid}: unassigned internal token")
        if not content_tokens and rec["units"]["n_content_units"]:
            fail(f"{sid}: content units without tokens")
        numbers = [rec["model_output"]["neg_logit"], rec["model_output"]["pos_logit"], *rec["rfem"]["head_weights"]]
        for variant in VARIANTS:
            block = rec["rfem"]["variants"][variant]
            if sorted(block["per_k"]) != K_KEYS:
                fail(f"{sid}/{variant}: missing K outputs")
                continue
            for key in K_KEYS:
                e = block["per_k"][key]
                numbers += e["token_scores"] + e["word_scores"] + e["thresholds"]
                ind = independent_diagnostics(e["word_scores"], rec["units"]["is_content"])
                d = e["word_diagnostics"]
                if (ind["is_empty"], ind["n_nonzero"], ind["n_tied_units"]) != (e["is_empty"], d["n_nonzero"], d["n_tied_units"]):
                    fail(f"{sid}/{variant}/K{key}: empty/tie diagnostics disagree with independent recomputation")
                if ind["ranking"] != e["content_ranking"]:
                    fail(f"{sid}/{variant}/K{key}: ranking is not descending score with positional ties")
                expected_words = [0.0] * rec["units"]["n_units"]
                for score, unit in zip(e["token_scores"], rec["unit_of_token"]):
                    if unit >= 0:
                        expected_words[unit] += score
                if expected_words != e["word_scores"]:
                    fail(f"{sid}/{variant}/K{key}: word scores are not subword sums")
        for key in K_KEYS:  # sensitivity variant keeps exactly the primary survivors
            p = rec["rfem"]["variants"][PRIMARY]["per_k"][key]
            s = rec["rfem"]["variants"][SENSITIVITY]["per_k"][key]
            if [x != 0 for x in p["token_scores"]] != [x != 0 for x in s["token_scores"]] or p["is_empty"] != s["is_empty"]:
                fail(f"{sid}/K{key}: sensitivity variant survivors differ from primary")
            if p["thresholds"] != s["thresholds"]:
                fail(f"{sid}/K{key}: sensitivity variant thresholds differ")
        if not all(math.isfinite(x) for x in numbers):
            fail(f"{sid}: non-finite value")


def shap_parity(records: list[dict], scores: dict, shap_records: dict, failures: dict) -> dict:
    out = {"max_abs_logit_diff": 0.0, "prediction_mismatches": [], "unit_mismatches": []}
    for rec in records:
        sid, mo = rec["sentence_id"], rec["model_output"]
        ref = scores[sid]
        diff = max(abs(mo["neg_logit"] - float(ref["neg_score"])), abs(mo["pos_logit"] - float(ref["pos_score"])))
        out["max_abs_logit_diff"] = max(out["max_abs_logit_diff"], diff)
        if mo["prediction"] != ref["prediction"]:
            out["prediction_mismatches"].append(sid)
        sr, u = shap_records[sid], rec["units"]
        if (u["words"], u["is_content"], u["unit_kinds"], u["tokens_per_unit"]) != (
                sr["words"], sr["is_content"], sr["unit_kinds"], sr["tokens_per_unit"]):
            out["unit_mismatches"].append(sid)
    if out["max_abs_logit_diff"] > TOLERANCE:
        failures.setdefault("shap_parity", []).append(f"logit diff {out['max_abs_logit_diff']} > {TOLERANCE}")
    if out["prediction_mismatches"] or out["unit_mismatches"]:
        failures.setdefault("shap_parity", []).append(f"mismatches {out}")
    return out


def regression_checks(records: list[dict], s1_s10: dict, failures: dict) -> dict:
    out = {"max_abs_logit_diff_vs_shap_label_check": 0.0, "fixture_exact": {}}
    for rec in records:
        ref = s1_s10[rec["sentence_id"]]
        mo = rec["model_output"]
        out["max_abs_logit_diff_vs_shap_label_check"] = max(
            out["max_abs_logit_diff_vs_shap_label_check"],
            abs(mo["neg_logit"] - ref["neg_logit"]), abs(mo["pos_logit"] - ref["pos_logit"]))
        if mo["prediction"] != ref["prediction"] or mo["correct"] != 1:
            failures.setdefault("regression", []).append(f"{rec['sentence_id']}: prediction mismatch")
        fixture = FIXTURES / f"bert_{rec['sentence_id']}.npz"
        if fixture.exists():
            with np.load(fixture) as data:
                exact = all(np.array_equal(np.asarray(rec["rfem"]["variants"][PRIMARY]["per_k"][key]["token_scores"],
                                                      dtype=np.float32), data[f"k{i}_readout_row"])
                            for i, key in enumerate(K_KEYS))
                exact &= np.array_equal(np.asarray(rec["rfem"]["head_weights"], dtype=np.float32), data["weights"])
            out["fixture_exact"][rec["sentence_id"]] = bool(exact)
            if not exact:
                failures.setdefault("regression", []).append(f"{rec['sentence_id']}: differs from TRDP1 fixture")
    if out["max_abs_logit_diff_vs_shap_label_check"] > TOLERANCE:
        failures.setdefault("regression", []).append("S1-S10 logits differ from the SHAP label check")
    return out


def rerun_and_resume(rows: list[dict], reference: list[dict], settings: dict, failures: dict) -> dict:
    (ROOT / "tmp").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bert_smoke_", dir=ROOT / "tmp"))
    out = {}
    try:
        # deterministic rerun from scratch
        run(rows, work / "rerun", settings, tag="rerun")
        rerun = load_records(work / "rerun", rows)
        out["deterministic_rerun_equal"] = [strip_volatile(a) for a in rerun] == [strip_volatile(b) for b in reference]
        # interrupted run (2 sentences, one injected failure) then resume
        first = run(rows, work / "resume", settings, tag="resume_part1", limit=3, fail_ids=[rows[1]["sentence_id"]])
        out["interrupted_status"] = first["status"]
        out["failure_record_written"] = (work / "resume" / "failures" / f"{rows[1]['sentence_id']}.json").exists()
        failure = read_json(work / "resume" / "failures" / f"{rows[1]['sentence_id']}.json")
        out["failure_record_has_traceback"] = "Traceback" in failure["traceback"]
        second = run(rows, work / "resume", settings, tag="resume_part2")
        out["resumed_from_existing_records"] = second["resumed_from_existing_records"]
        out["resume_status"] = second["status"]
        out["failure_record_cleared_after_success"] = not any((work / "resume" / "failures").iterdir())
        resumed = load_records(work / "resume", rows)
        out["resumed_equal_to_uninterrupted"] = [strip_volatile(a) for a in resumed] == [strip_volatile(b) for b in reference]
        same_csv = (work / "resume" / "sentence_level.csv").read_text(encoding="utf-8").splitlines()
        ref_csv = (SMOKE / "evaluation" / "sentence_level.csv").read_text(encoding="utf-8").splitlines()
        drop_runtime = lambda lines: [",".join(line.split(",")[:-1]) for line in lines]  # noqa: E731
        out["consolidated_csv_equal_ignoring_runtime"] = drop_runtime(same_csv) == drop_runtime(ref_csv)
        # a record from different settings must be refused, not mixed
        tampered = read_json(work / "resume" / "records" / f"{rows[0]['sentence_id']}.json")
        tampered["settings_signature"] = "0" * 64
        write_json(work / "resume" / "records" / f"{rows[0]['sentence_id']}.json", tampered)
        try:
            run(rows, work / "resume", settings, tag="resume_part3")
            out["foreign_signature_refused"] = False
        except RuntimeError:
            out["foreign_signature_refused"] = True
    finally:
        shutil.rmtree(work, ignore_errors=True)
    expected = {"deterministic_rerun_equal": True, "interrupted_status": "incomplete", "failure_record_written": True,
                "failure_record_has_traceback": True, "resumed_from_existing_records": 2, "resume_status": "complete",
                "failure_record_cleared_after_success": True, "resumed_equal_to_uninterrupted": True,
                "consolidated_csv_equal_ignoring_runtime": True, "foreign_signature_refused": True}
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
    scores, shap_records, s1_s10 = shap_references()
    failures: dict = {}

    check_records(eval_records, eval_rows, settings, failures, "evaluation_records")
    check_records(reg_records, reg_rows, settings, failures, "regression_records")
    parity = shap_parity(eval_records, scores, shap_records, failures)
    regression = regression_checks(reg_records, s1_s10, failures)
    rerun = rerun_and_resume(eval_rows, eval_records, settings, failures)
    progress = {name: read_json(SMOKE / name / "progress.json") for name in ("evaluation", "regression_S1_S10")}
    for name, p in progress.items():
        if p["status"] != "complete" or p["failures"]:
            failures.setdefault("progress", []).append(f"{name}: {p['status']} {p['failures']}")

    summary = {
        "created_utc": utc_now(),
        "settings_signature": settings["signature"],
        "smoke_ids": smoke_ids,
        "regression_ids": [r["sentence_id"] for r in reg_rows],
        "parity_tolerance": TOLERANCE,
        "shap_parity": parity,
        "regression": regression,
        "rerun_and_resume": rerun,
        "per_sentence": [
            {"sentence_id": rec["sentence_id"], "T": rec["attention"]["T"], "n_content_units": rec["units"]["n_content_units"],
             "multi_piece_units": rec["units"]["multi_piece_units"], "prediction": rec["model_output"]["prediction"],
             "gold_label": rec["gold_label"],
             "nonzero_content_words_by_k": {k: rec["rfem"]["variants"][PRIMARY]["per_k"][k]["word_diagnostics"]["n_nonzero"]
                                            for k in K_KEYS},
             "empty_by_k": {k: rec["rfem"]["variants"][PRIMARY]["per_k"][k]["is_empty"] for k in K_KEYS},
             "nonzero_tied_units_by_k": {k: rec["rfem"]["variants"][PRIMARY]["per_k"][k]["word_diagnostics"]["n_nonzero_tied_units"]
                                         for k in K_KEYS},
             "runtime_s": rec["runtime"]["total_s"]}
            for rec in eval_records + reg_records],
        "failures": failures,
        "all_checks_passed": not failures,
    }
    write_json(SMOKE / "smoke_checks.json", summary)
    print(json.dumps({k: summary[k] for k in ("shap_parity", "regression", "rerun_and_resume", "failures",
                                              "all_checks_passed")}, indent=1))
    return 0 if summary["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
