"""BERT RFEM text metrics, reusing the completed SHAP text evaluation code unchanged.

Reused read-only (imported from the SHAP folders, hashed before and after):
  bert_clip_shap_faithfulness_metrics/src : metrics_core (ranking, top-k cuts, keep masks, sentence_metrics),
                                            rationale_reference (SST lexical proxy, P/R/F1)
  bert_clip_partition_shap_500/src        : whole_word_masker (deletion masker), faithfulness.deletion_count,
                                            run_experiment.build_scorer / setup (frozen BERT scorer), model_outputs
Only the ranking input changes: ``rank_content_words`` receives RFEM word scores (all >= 0, so |score| = score and
the order is descending RFEM score with positional ties) instead of SHAP margin values. Original decision scores
s(x), the model constant S_model and the 468-sentence rationale subset are the SHAP evaluation's own.

Harness check: the same plan/score/metric code is also run with the stored SHAP values; it must rebuild the
stored SHAP deletion texts exactly and reproduce the stored SHAP per-sentence metrics.

Run:
    & '__RFEM_PYTHON__' bert_rfem_500\\src\\evaluate_metrics.py [--out outputs/metrics]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True  # importing the SHAP modules must never write into their folders

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
TRDP2 = ROOT.parent
METRICS_SRC = TRDP2 / "bert_clip_shap_faithfulness_metrics" / "src"
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(METRICS_SRC))

import numpy as np  # noqa: E402
import shap  # noqa: F401,E402  (the SHAP evaluator imports shap before CUDA initialises)

from source_link import SOURCE_ROOT, load_own_config, source_file_hashes  # noqa: E402  (adds SHAP src to path)
from metrics_core import (comprehensiveness_keep, fraction_label, rank_content_words, sentence_metrics,  # noqa: E402
                          sufficiency_keep, top_k_by_fraction)
from rationale_reference import SstLexicon, precision_recall_f1, sentence_reference  # noqa: E402
from io_utils import environment_versions, load_config, read_csv, save_json, write_csv  # noqa: E402
from model_outputs import MARGIN, predict_label, score_in_batches  # noqa: E402
from run_experiment import _release_memory, build_scorer, load_complete_records, setup  # noqa: E402
from whole_word_masker import create_word_masker, render_coalition  # noqa: E402

from generate import PRIMARY, SENSITIVITY, VARIANTS, evaluation_rows, load_settings  # noqa: E402
from p01_paths import read_json, sha256_file, utc_now  # noqa: E402

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
RATIONALE = ("precision", "recall", "f1")
HEADLINE = {  # column -> (label, direction)
    "comprehensiveness": ("Comprehensiveness", "higher"),
    "sufficiency": ("Sufficiency", "lower"),
    "deletion_aopc": ("Deletion AOPC", "higher"),
    "rationale_precision": ("Rationale precision (SST lexical proxy)", "higher"),
    "rationale_recall": ("Rationale recall (SST lexical proxy)", "higher"),
    "rationale_f1": ("Rationale F1 (SST lexical proxy)", "higher"),
}
METRICS_FOLDER = TRDP2 / "bert_clip_shap_faithfulness_metrics"


def folder_hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}


# ── inputs ──────────────────────────────────────────────────────────────────
def load_rfem_records(settings: dict) -> list[dict]:
    rows = evaluation_rows()
    records = []
    for row in rows:
        rec = read_json(EXP / "outputs" / "values" / "full" / "records" / f"{row['sentence_id']}.json")
        if rec["settings_signature"] != settings["signature"] or rec["text_sha256"] != row["text_sha256"]:
            raise RuntimeError(f"{row['sentence_id']}: record does not match the frozen settings/input")
        records.append(rec)
    return records


# ── planning ────────────────────────────────────────────────────────────────
def build_cuts(text: str, words: list[str], is_content: list[int], scores: list[float], masker, fractions) -> dict:
    order = rank_content_words(is_content, scores)
    values = np.asarray(scores, dtype=np.float64)
    cuts = []
    for fraction, k, top in top_k_by_fraction(order, fractions):
        boundary_tie = k < len(order) and abs(values[order[k - 1]]) == abs(values[order[k]])
        cuts.append({
            "fraction": fraction, "k": k, "top": top, "top_words": [words[i] for i in top],
            "zero_score_selected": int(sum(values[i] == 0.0 for i in top)),
            "boundary_tie": bool(boundary_tie),
            "comp_text": render_coalition(masker, text, comprehensiveness_keep(is_content, top)),
            "suff_text": render_coalition(masker, text, sufficiency_keep(is_content, top)),
        })
    return {"order": order, "cuts": cuts}


def rfem_plans(records, shap_records, rows, masker, fractions) -> dict:
    plans = {}
    for variant in VARIANTS:
        for key in K_KEYS:
            items = []
            for rec, srec, row in zip(records, shap_records, rows, strict=True):
                e = rec["rfem"]["variants"][variant]["per_k"][key]
                built = build_cuts(row["text"], rec["units"]["words"], rec["units"]["is_content"], e["word_scores"],
                                   masker, fractions)
                if built["order"] != e["content_ranking"]:
                    raise RuntimeError(f"{rec['sentence_id']}/{variant}/{key}: ranking differs from generator")
                items.append({"rec": rec, "srec": srec, "entry": e, **built})
            plans[(variant, key)] = items
    return plans


def shap_harness_plans(shap_records, rows, masker, fractions) -> list[dict]:
    items = []
    for srec, row in zip(shap_records, rows, strict=True):
        values = np.asarray(srec["word_values"], dtype=np.float64)[:, MARGIN].tolist()
        built = build_cuts(row["text"], srec["words"], srec["is_content"], values, masker, fractions)
        stored = {float(r["fraction"]): r for r in srec["faithfulness_rows"] if r["ranking"] == "shap_abs"}
        for cut in built["cuts"]:
            ref = stored[cut["fraction"]]
            cut["matches_stored"] = (cut["comp_text"] == ref["perturbed_text"]
                                     and [int(v) for v in str(ref["deleted_word_indices"]).split()] == cut["top"])
            cut["stored_comp_margin"] = float(ref["margin_after"])
        items.append({"srec": srec, **built})
    return items


# ── metrics ─────────────────────────────────────────────────────────────────
def metric_row(srec, cuts, comp_margins, suff_margins, epsilon, scale, reference) -> dict:
    m = sentence_metrics(srec["scores"][MARGIN], comp_margins, suff_margins, epsilon)
    row = {
        "original_margin": float(srec["scores"][MARGIN]), "direction": m["direction"],
        "original_decision_score": m["decision_score"], "model_scale_mean_abs_decision_score": scale,
        "comprehensiveness": m["raw_comprehensiveness"] / scale, "sufficiency": m["raw_sufficiency"] / scale,
        "deletion_aopc": m["deletion_aopc"],
        "comprehensiveness_raw": m["raw_comprehensiveness"], "sufficiency_raw": m["raw_sufficiency"],
    }
    for pos, cut in enumerate(cuts):
        label = fraction_label(cut["fraction"])
        row[f"top_k_{label}"] = cut["k"]
        row[f"comprehensiveness_{label}"] = m["comp_by_fraction"][pos] / scale
        row[f"sufficiency_{label}"] = m["suff_by_fraction"][pos] / scale
        row[f"deletion_normalized_drop_{label}"] = m["normalized_drop_by_fraction"][pos]
        row[f"comprehensiveness_raw_{label}"] = m["comp_by_fraction"][pos]
        row[f"sufficiency_raw_{label}"] = m["suff_by_fraction"][pos]
    row["rationale_reference_word_count"] = len(reference)
    row["rationale_evaluated"] = int(bool(reference))
    scores = np.asarray([precision_recall_f1(cut["top"], reference) for cut in cuts]) if reference else None
    for pos, name in enumerate(RATIONALE):
        row[f"rationale_{name}"] = float(np.mean(scores[:, pos])) if reference else "NA"
        for fpos, cut in enumerate(cuts):
            row[f"rationale_{name}_{fraction_label(cut['fraction'])}"] = float(scores[fpos, pos]) if reference else "NA"
    return row


def mean(values) -> float:
    values = [float(v) for v in values]
    return float(np.mean(values)) if values else float("nan")


def summarize(rows: list[dict], variant: str, key: str, failures: int) -> dict:
    sub = [r for r in rows if r["variant"] == variant and r["k"] == key]
    evaluated = [r for r in sub if r["rationale_evaluated"]]
    nonempty = [r for r in sub if not r["is_empty"]]
    empty = [r for r in sub if r["is_empty"]]
    out = {"variant": variant, "filter_behavior": sub[0]["filter_behavior"], "k": float(key), "sentences": len(sub),
           "rationale_sentences": len(evaluated), "failures": failures}
    for col in HEADLINE:
        pool = evaluated if col.startswith("rationale_") else sub
        out[col] = mean(r[col] for r in pool)
        out[f"{col}_nonempty"] = mean(r[col] for r in nonempty if not col.startswith("rationale_") or r["rationale_evaluated"])
        out[f"{col}_empty"] = mean(r[col] for r in empty if not col.startswith("rationale_") or r["rationale_evaluated"])
    retained = np.asarray([r["retained_word_fraction"] for r in sub], dtype=np.float64)
    out.update({
        "empty_map_rate": mean(r["is_empty"] for r in sub), "empty_maps": len(empty), "nonempty_maps": len(nonempty),
        "retained_word_fraction_mean": float(retained.mean()), "retained_word_fraction_median": float(np.median(retained)),
        "retained_word_fraction_p10": float(np.quantile(retained, 0.1)),
        "retained_word_fraction_p90": float(np.quantile(retained, 0.9)),
        "tied_ranking_rate": mean(r["any_boundary_tie"] for r in sub),
        "any_tie_rate": mean(r["has_ties"] for r in sub),
        "nonzero_tie_rate": mean(r["n_nonzero_tied_units"] > 0 for r in sub),
        "mean_zero_score_selected_fraction": mean(r["zero_score_selected_fraction"] for r in sub),
        "cls_sink_mass_mean": mean(r["cls_sink_mass_fraction"] for r in sub),
        "sep_sink_mass_mean": mean(r["sep_sink_mass_fraction"] for r in sub),
        "special_sink_mass_mean": mean(r["cls_sink_mass_fraction"] + r["sep_sink_mass_fraction"] for r in sub),
        "generation_runtime_s_mean": mean(r["generation_runtime_s"] for r in sub),
    })
    return out


def write_tables(out_dir: Path, summary: list[dict], shap_ref: dict) -> None:
    def fmt(v):
        return "NA" if v != v else f"{v:.4f}"

    for variant, stem, title in ((PRIMARY, "summary_table", "BERT RFEM (literal_trdp1, binary filter): text metrics by K"),
                                 (SENSITIVITY, "sensitivity_summary_table",
                                  "BERT RFEM sensitivity analysis (bert_value_preserving): text metrics by K")):
        rows = [s for s in summary if s["variant"] == variant]
        header = ["Metric", "SHAP (reference)"] + [f"RFEM K={s['k']}" for s in rows]
        lines = [f"# {title}", "",
                 "500 frozen SST-2 sentences; rationale rows over the 468 sentences with at least one SST reference word. "
                 "No best K is selected. SHAP column = completed Partition SHAP evaluation (read-only reference).", "",
                 "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        csv_rows = []
        for col, (label, direction) in HEADLINE.items():
            arrow = "↑" if direction == "higher" else "↓"
            values = [shap_ref[col]] + [s[col] for s in rows]
            lines.append(f"| {label} {arrow} | " + " | ".join(fmt(v) for v in values) + " |")
            csv_rows.append({"metric": col, "direction": direction, "shap_reference": shap_ref[col],
                             **{f"rfem_k{s['k']}": s[col] for s in rows}})
        for col, label in (("empty_map_rate", "Empty-map rate"), ("retained_word_fraction_mean", "Mean retained-word fraction"),
                           ("tied_ranking_rate", "Tied-ranking rate (tie at a top-k cut)")):
            lines.append(f"| {label} | — | " + " | ".join(fmt(s[col]) for s in rows) + " |")
            csv_rows.append({"metric": col, "direction": "diagnostic", "shap_reference": "",
                             **{f"rfem_k{s['k']}": s[col] for s in rows}})
        (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_csv(out_dir / f"{stem}.csv", csv_rows)
        tex = ["% generated by bert_rfem_500/src/evaluate_metrics.py", "\\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
               "\\hline", " & ".join(header).replace("K=", "$K$=") + " \\\\", "\\hline"]
        for col, (label, direction) in HEADLINE.items():
            arrow = "$\\uparrow$" if direction == "higher" else "$\\downarrow$"
            values = [shap_ref[col]] + [s[col] for s in rows]
            tex.append(f"{label} {arrow} & " + " & ".join(fmt(v) for v in values) + " \\\\")
        tex += ["\\hline", "\\end{tabular}", ""]
        (out_dir / f"{stem}.tex").write_text("\n".join(tex), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/metrics")
    args = parser.parse_args(argv)
    out_dir = EXP / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log_lines = []

    def log(msg):
        line = f"[{utc_now()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    source_before, metrics_before = source_file_hashes(), folder_hashes(METRICS_FOLDER)
    own = load_own_config()
    config = load_config()
    fractions = [float(f) for f in own["fractions"]]
    epsilon = float(own["normalization_epsilon"])
    settings = load_settings("cpu")
    rows, shap_all = load_complete_records(config)
    shap_records = shap_all["bert"]
    records = load_rfem_records(settings)
    progress = read_json(EXP / "outputs" / "values" / "full" / "progress.json")
    checks: dict[str, Any] = {
        "fractions_equal_shap_evaluation": fractions == [0.1, 0.2, 0.3, 0.5],
        "epsilon_equal_shap_evaluation": epsilon == 1e-6,
        "rfem_records_500": len(records) == 500,
        "generation_complete_no_failures": progress["status"] == "complete" and not progress["failures"]
        and progress["complete"] == 500,
        "order_matches_shap": [r["sentence_id"] for r in records] == [r["sentence_id"] for r in shap_records],
        "word_units_match_shap": all(r["units"]["words"] == s["words"] and r["units"]["is_content"] == s["is_content"]
                                     for r, s in zip(records, shap_records)),
        "rfem_predictions_match_shap": all(r["model_output"]["prediction"] == s["prediction"]
                                           for r, s in zip(records, shap_records)),
    }
    tolerance = float(config["tolerances"]["batch_parity"]["bert"])
    logit_diff = max(max(abs(r["model_output"]["neg_logit"] - s["scores"][0]), abs(r["model_output"]["pos_logit"] - s["scores"][1]))
                     for r, s in zip(records, shap_records))
    checks["rfem_logits_match_shap_within_tolerance"] = logit_diff <= tolerance
    log(f"loaded 500 RFEM + 500 SHAP records; max |RFEM logit - SHAP logit| = {logit_diff:.2e} (tol {tolerance})")

    settings_r = own["rationale"]
    lexicon = SstLexicon(Path(settings_r["sst_dictionary_path"]), Path(settings_r["sst_sentiment_labels_path"]))
    references, reference_rows = {}, []
    for srec in shap_records:
        words = sentence_reference(lexicon, srec["words"], srec["is_content"])
        references[srec["sentence_id"]] = [w["word_index"] for w in words if w["is_reference"]]
        reference_rows.extend({"sentence_id": srec["sentence_id"], **w} for w in words)
    evaluated = sum(bool(v) for v in references.values())
    checks["rationale_evaluable_sentences_468"] = evaluated == 468

    masker = create_word_masker()
    plans = rfem_plans(records, shap_records, rows, masker, fractions)
    harness = shap_harness_plans(shap_records, rows, masker, fractions)
    checks["harness_rebuilds_stored_shap_deletions"] = all(c["matches_stored"] for p in harness for c in p["cuts"])
    log("plans built: " + ", ".join(f"{k}={v}" for k, v in checks.items() if "harness" in k))

    # unique texts in deterministic first-appearance order
    texts, seen = [], set()
    def add(text):
        if text not in seen:
            seen.add(text)
            texts.append(text)
    for row in rows:
        add(row["text"])
    for items in list(plans.values()) + [harness]:
        for item in items:
            for cut in item["cuts"]:
                add(cut["comp_text"])
                add(cut["suff_text"])
    device = setup(config)
    t0 = time.perf_counter()
    scorer, info = build_scorer("bert", config, device)
    scores = score_in_batches(scorer, texts, int(config["batch_sizes"]["score"]["bert"]))
    evaluations, device_name = int(scorer.text_evaluations), str(scorer.device)
    del scorer
    _release_memory()
    scoring_s = time.perf_counter() - t0
    margin_of = {text: float(scores[i, MARGIN]) for i, text in enumerate(texts)}
    checks["scores_finite"] = bool(np.all(np.isfinite(scores)))
    checks["bert_semantic_check"] = bool(info["semantic_check_passed"])
    checks["bert_frozen"] = bool(info["frozen"]["frozen"])
    rescored = np.asarray([scores[i] for i in range(len(rows))])
    stored = np.asarray([s["scores"] for s in shap_records], dtype=np.float64)
    original_err = float(np.max(np.abs(rescored - stored)))
    checks["rescored_originals_match_stored"] = original_err <= tolerance
    log(f"scored {len(texts)} unique texts ({evaluations} evaluations) on {device_name} in {scoring_s:.1f}s; "
        f"max |rescored original - stored| = {original_err:.2e}")

    margins = np.asarray([s["scores"][MARGIN] for s in shap_records], dtype=np.float64)
    scale = float(np.mean(np.abs(margins)))

    # harness: SHAP ranking through this code reproduces the stored SHAP metrics
    shap_metric_rows = {r["sentence_id"]: r for r in read_csv(METRICS_FOLDER / "outputs" / "per_sentence_metrics.csv")
                        if r["model"] == "bert"}
    harness_err = {c: 0.0 for c in HEADLINE}
    comp_err = 0.0
    for item in harness:
        srec = item["srec"]
        comp = [margin_of[c["comp_text"]] for c in item["cuts"]]
        comp_err = max(comp_err, max(abs(a - c["stored_comp_margin"]) for a, c in zip(comp, item["cuts"])))
        stored_comp = [c["stored_comp_margin"] for c in item["cuts"]]  # SHAP evaluator used stored deletion margins
        suff = [margin_of[c["suff_text"]] for c in item["cuts"]]
        row = metric_row(srec, item["cuts"], stored_comp, suff, epsilon, scale, references[srec["sentence_id"]])
        ref = shap_metric_rows[srec["sentence_id"]]
        for col in HEADLINE:
            if ref[col] != "NA":
                harness_err[col] = max(harness_err[col], abs(row[col] - float(ref[col])))
    harness_tol = tolerance / scale * 2 + 1e-9
    checks["harness_rescored_deletions_match_stored"] = comp_err <= tolerance
    checks["harness_reproduces_shap_metrics"] = all(v <= harness_tol for v in harness_err.values())
    log(f"harness: max |metric - stored SHAP metric| = {max(harness_err.values()):.2e} (tol {harness_tol:.1e}); "
        f"deletion margins {comp_err:.2e}")

    # RFEM metrics
    per_sentence, audit = [], []
    for (variant, key), items in plans.items():
        for item in items:
            rec, srec, e, cuts = item["rec"], item["srec"], item["entry"], item["cuts"]
            comp = [margin_of[c["comp_text"]] for c in cuts]
            suff = [margin_of[c["suff_text"]] for c in cuts]
            row = {"model": "bert", "variant": variant, "filter_behavior": rec["rfem"]["variants"][variant]["filter_behavior"],
                   "k": key, "row_index": rec["row_index"], "sentence_id": rec["sentence_id"],
                   "gold_label": rec["gold_label"], "prediction": srec["prediction"], "correct": int(srec["correct"]),
                   "content_word_count": rec["units"]["n_content_units"],
                   **metric_row(srec, cuts, comp, suff, epsilon, scale, references[rec["sentence_id"]])}
            d = e["word_diagnostics"]
            selected = sum(c["k"] for c in cuts)
            row.update({
                "is_empty": int(e["is_empty"]), "ranking_is_meaningful": int(not e["is_empty"]),
                "n_nonzero_content_words": d["n_nonzero"], "retained_word_fraction": e["retained_word_fraction"],
                "has_ties": int(d["has_ties"]), "n_tied_units": d["n_tied_units"],
                "n_nonzero_tied_units": d["n_nonzero_tied_units"],
                "any_boundary_tie": int(any(c["boundary_tie"] for c in cuts)),
                "zero_score_selected_fraction": sum(c["zero_score_selected"] for c in cuts) / selected,
                "cls_sink_mass_fraction": e["cls_sink_mass_fraction"], "sep_sink_mass_fraction": e["sep_sink_mass_fraction"],
                "generation_runtime_s": rec["runtime"]["total_s"],
            })
            for c in cuts:
                label = fraction_label(c["fraction"])
                row[f"boundary_tie_{label}"] = int(c["boundary_tie"])
                row[f"zero_score_selected_{label}"] = c["zero_score_selected"]
                audit.append({"variant": variant, "k": key, "sentence_id": rec["sentence_id"], "fraction": c["fraction"],
                              "top_k": c["k"], "top_word_indices": " ".join(map(str, c["top"])),
                              "top_words": " | ".join(c["top_words"]), "zero_score_selected": c["zero_score_selected"],
                              "boundary_tie": int(c["boundary_tie"]), "map_is_empty": int(e["is_empty"]),
                              "comprehensiveness_text": c["comp_text"], "comprehensiveness_margin": margin_of[c["comp_text"]],
                              "comprehensiveness_prediction": predict_label(margin_of[c["comp_text"]]),
                              "sufficiency_text": c["suff_text"], "sufficiency_margin": margin_of[c["suff_text"]],
                              "sufficiency_prediction": predict_label(margin_of[c["suff_text"]])})
            per_sentence.append(row)

    finite_cols = [c for c in per_sentence[0] if isinstance(per_sentence[0][c], float)]
    nonfinite = [(r["sentence_id"], c) for r in per_sentence for c in finite_cols
                 if isinstance(r[c], float) and not np.isfinite(r[c])]
    checks["metrics_finite_or_documented_na"] = not nonfinite and all(
        (r["rationale_f1"] == "NA") == (not references[r["sentence_id"]]) for r in per_sentence)
    checks["per_sentence_rows_500_x_8"] = len(per_sentence) == 500 * len(VARIANTS) * len(K_KEYS)

    summary = [summarize(per_sentence, v, k, len(progress["failures"])) for v in VARIANTS for k in K_KEYS]
    by_fraction = []
    for v in VARIANTS:
        for k in K_KEYS:
            sub = [r for r in per_sentence if r["variant"] == v and r["k"] == k]
            ev = [r for r in sub if r["rationale_evaluated"]]
            for f in fractions:
                label = fraction_label(f)
                by_fraction.append({"variant": v, "k": float(k), "fraction": f, "sentences": len(sub),
                                    "mean_top_k": mean(r[f"top_k_{label}"] for r in sub),
                                    "comprehensiveness": mean(r[f"comprehensiveness_{label}"] for r in sub),
                                    "sufficiency": mean(r[f"sufficiency_{label}"] for r in sub),
                                    "deletion_normalized_drop": mean(r[f"deletion_normalized_drop_{label}"] for r in sub),
                                    "boundary_tie_rate": mean(r[f"boundary_tie_{label}"] for r in sub),
                                    "zero_score_selected_mean": mean(r[f"zero_score_selected_{label}"] for r in sub),
                                    "rationale_sentences": len(ev),
                                    **{f"rationale_{n}": mean(r[f"rationale_{n}_{label}"] for r in ev) for n in RATIONALE}})
    shap_ref = {}
    sh_rows = list(shap_metric_rows.values())
    for col in HEADLINE:
        pool = [r for r in sh_rows if r[col] != "NA"]
        shap_ref[col] = mean(r[col] for r in pool)

    checks["source_shap_experiment_unchanged"] = source_file_hashes() == source_before
    checks["shap_metrics_folder_unchanged"] = folder_hashes(METRICS_FOLDER) == metrics_before
    gate = all(checks.values())
    result = {
        "gate_passed": gate, "checks": checks, "completed_utc": utc_now(), "runtime_s": time.perf_counter() - started,
        "scoring": {"device": device_name, "unique_texts": len(texts), "model_evaluations": evaluations,
                    "scoring_runtime_s": scoring_s, "batch_size": int(config["batch_sizes"]["score"]["bert"]),
                    "tolerance": tolerance, "max_abs_rescored_original_minus_stored": original_err,
                    "max_abs_rfem_logit_minus_shap": logit_diff},
        "harness": {"max_abs_metric_minus_stored_shap": harness_err, "tolerance": harness_tol,
                    "max_abs_rescored_deletion_margin_minus_stored": comp_err},
        "model_scale_mean_abs_decision_score": scale,
        "sentences_with_abs_margin_below_1e-3": int(np.sum(np.abs(margins) < 1e-3)),
        "rationale": {"evaluated_sentences": evaluated, "excluded_sentences": 500 - evaluated,
                      "excluded_sentence_ids": [s for s, v in references.items() if not v],
                      "reference_words": int(sum(w["is_reference"] for w in reference_rows)),
                      "content_words": len(reference_rows),
                      "lookup_sources": dict(Counter(w["lookup_source"] for w in reference_rows))},
        "settings_signature": settings["signature"], "fractions": fractions, "epsilon": epsilon,
        "shap_reference_means": shap_ref,
        "reused_code_sha256": {name: sha256_file(METRICS_SRC / name) for name in ("metrics_core.py", "rationale_reference.py")}
        | {name: sha256_file(SOURCE_ROOT / "src" / name) for name in
           ("whole_word_masker.py", "faithfulness.py", "bert_backend.py", "model_outputs.py", "run_experiment.py")},
        "environment": environment_versions(),
    }
    save_json(out_dir / "metric_checks.json", result)
    if not gate:
        raise RuntimeError(f"gate failed: {[k for k, v in checks.items() if not v]}")
    write_csv(out_dir / "per_sentence_metrics.csv", per_sentence)
    write_csv(out_dir / "summary_by_k.csv", summary)
    write_csv(out_dir / "aggregate_by_fraction.csv", by_fraction)
    write_csv(out_dir / "perturbation_audit.csv", audit)
    write_csv(out_dir / "rationale_reference_words.csv", reference_rows)
    write_tables(out_dir, summary, shap_ref)
    for s in summary:
        log(f"{s['variant']:22s} K={s['k']:.1f} comp={s['comprehensiveness']:.4f} suff={s['sufficiency']:.4f} "
            f"aopc={s['deletion_aopc']:.4f} P={s['rationale_precision']:.4f} R={s['rationale_recall']:.4f} "
            f"F1={s['rationale_f1']:.4f} empty={s['empty_map_rate']:.3f} retained={s['retained_word_fraction_mean']:.3f}")
    log(f"all {len(checks)} checks passed")
    (EXP / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    (EXP / "outputs" / "logs" / f"evaluate_metrics_{out_dir.name}.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
