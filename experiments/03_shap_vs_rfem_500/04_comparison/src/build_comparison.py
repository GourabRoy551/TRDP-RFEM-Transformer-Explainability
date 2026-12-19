"""Prompt 09: verified SHAP-versus-RFEM comparison (headline tables, per-sample joins, paired statistics, checks).

Nothing is re-run: SHAP and RFEM values are read from the frozen, audited outputs. Text results are joined strictly
by sentence_id and vision results by image_id; duplicates, missing pairs, non-finite values and silent exclusions
abort the build.

Sign convention for paired differences: ``improvement = RFEM - SHAP`` for higher-is-better metrics and
``SHAP - RFEM`` for lower-is-better metrics, so a POSITIVE improvement always means RFEM is better than SHAP.
The raw ``rfem_minus_shap`` difference is saved alongside.

Run (from rfem_500_experiments/):
    & '__RFEM_PYTHON__' comparison\\src\\build_comparison.py
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (COMP, EXPERIMENTS, K_KEYS, MODEL_LABEL, ROOT, SHAP_TEXT_KEY, TEXT_METRICS, TEXT_SHAP,  # noqa: E402
                    TEXT_SHAP_METRICS, VISION_METRICS, VISION_SHAP, VISION_SHAP_METRICS, VISION_SHAP_VALUES,
                    frozen_image_ids, frozen_text_ids, jsonl, read_csv, read_json, sha256_file, utc_now, write_csv,
                    write_json)

BOOT = 10_000
SEED = 20261003
CHECKS: dict[str, bool] = {}
DETAILS: dict[str, object] = {}


def check(name: str, ok: bool, detail=None) -> None:
    CHECKS[name] = bool(ok)
    if detail is not None:
        DETAILS[name] = detail


def finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ── input verification ──────────────────────────────────────────────────────
def verify_sources() -> None:
    manifest = read_json(ROOT / "SOURCE_MANIFEST.json")
    changed = [k for k, e in manifest["shap_reference_results"].items()
               if e.get("exists") and sha256_file(Path(e["path"])) != e["sha256"]]
    check("shap_reference_results_unchanged_since_prompt01", not changed, changed)
    metric_src = []
    for group in manifest["metric_implementations"].values():
        for entry in list(group.get("src", {}).values()) + [v for v in group.values() if isinstance(v, dict) and "path" in v]:
            if entry.get("exists") and sha256_file(Path(entry["path"])) != entry["sha256"]:
                metric_src.append(entry["path"])
    check("shap_metric_code_unchanged_since_prompt01", not metric_src, metric_src)
    for key, exp in EXPERIMENTS.items():
        m = read_json(exp / "outputs" / "metrics" / "metric_checks.json")
        a = read_json(exp / "outputs" / "metrics" / "audit_recompute.json")
        r = read_json(exp / "outputs" / "metrics" / "reproducibility.json")
        p = read_json(exp / "outputs" / "values" / "full" / "progress.json")
        check(f"{key}_rfem_audits_passed", m["gate_passed"] and a["all_checks_passed"] and r["all_checks_passed"]
              and p["status"] == "complete" and not p["failures"] and p["complete"] == 500)
        config = read_json(exp / "config" / "experiment_config.json")
        check(f"{key}_k_values", config["k_values"] == [0.0, 0.3, 0.5, 1.0] and config["baseline_mode"] == "literal_trdp1")
    text_cfg = read_json(TEXT_SHAP / "config.json")
    vis_cfg = read_json(VISION_SHAP / "config.json")
    check("model_identifiers_match",
          read_json(EXPERIMENTS["bert"] / "config" / "experiment_config.json")["model"]["name_or_path"] == text_cfg["models"]["bert"]["name_or_path"]
          and read_json(EXPERIMENTS["clip_text"] / "config" / "experiment_config.json")["model"]["name_or_path"] == text_cfg["models"]["clip"]["name_or_path"]
          and read_json(EXPERIMENTS["clip_vision"] / "config" / "experiment_config.json")["model"]["name_or_path"] == vis_cfg["model_name"])
    shap_text_checks = read_json(TEXT_SHAP_METRICS / "outputs" / "checks.json")
    for key in ("bert", "clip_text"):
        rc = read_json(EXPERIMENTS[key] / "outputs" / "metrics" / "metric_checks.json")
        check(f"{key}_metric_definitions_match_shap",
              rc["fractions"] == shap_text_checks["fractions"] and rc["epsilon"] == shap_text_checks["normalization_epsilon"]
              and abs(rc["model_scale_mean_abs_decision_score"]
                      - shap_text_checks["comprehensiveness_sufficiency_scale"][SHAP_TEXT_KEY[key]]) < 1e-15
              and rc["rationale"]["evaluated_sentences"] == shap_text_checks["rationale"]["evaluated_sentences"] == 468)
    for key in ("bert", "clip_text"):
        s = read_json(EXPERIMENTS[key] / "outputs" / "values" / "full" / "run_settings.json")
        check(f"{key}_masker_is_shap_whole_word_v3", s["masker_version"] == "whole_word_v3_clitic_merge_no_boundary_placeholders")
    vc = read_json(EXPERIMENTS["clip_vision"] / "outputs" / "metrics" / "metric_checks.json")
    vown = read_json(VISION_SHAP_METRICS / "config.json")
    check("vision_metric_definitions_match_shap",
          vc["fractions"] == vown["aopc_fractions"] and vc["blur_kernel"] == vis_cfg["blur_kernel"] == 128
          and vc["pointing_tolerance_px"] == vown["pointing_game"]["tolerance_px"]
          and vc["strict_tolerance_px"] == vown["pointing_game"]["strict_tolerance_px"]
          and vc["boxes"]["boxes_sha256"] == vown["pointing_game"]["boxes_sha256"])
    vs = read_json(EXPERIMENTS["clip_vision"] / "outputs" / "values" / "full" / "run_settings.json")
    check("vision_preprocessing_is_shap_prepare_model_input", "prepare_model_input" in vs["preprocessing"])


# ── joins ───────────────────────────────────────────────────────────────────
def unique_index(rows: list[dict], key: str, label: str) -> dict:
    counts = Counter(r[key] for r in rows)
    dup = [k for k, c in counts.items() if c > 1]
    check(f"{label}_no_duplicates", not dup, dup[:10])
    return {r[key]: r for r in rows}


def join_text(key: str, ids: list[str]) -> tuple[list[dict], dict]:
    shap_rows = [r for r in read_csv(TEXT_SHAP_METRICS / "outputs" / "per_sentence_metrics.csv") if r["model"] == SHAP_TEXT_KEY[key]]
    shap = unique_index(shap_rows, "sentence_id", f"{key}_shap")
    check(f"{key}_shap_ids_equal_frozen_in_order", [r["sentence_id"] for r in shap_rows] == ids)
    rfem_rows = read_csv(EXPERIMENTS[key] / "outputs" / "metrics" / "per_sentence_metrics.csv")
    rfem = {}
    variants = sorted({r["variant"] for r in rfem_rows})
    for variant in variants:
        for k in K_KEYS:
            sub = [r for r in rfem_rows if r["variant"] == variant and r["k"] == k]
            idx = unique_index(sub, "sentence_id", f"{key}_{variant}_k{k}")
            check(f"{key}_{variant}_k{k}_ids_equal_frozen_in_order", [r["sentence_id"] for r in sub] == ids)
            rfem[(variant, k)] = idx
    records = {r["sentence_id"]: r for r in jsonl(TEXT_SHAP / "outputs" / "checkpoints" /
                                                    f"{SHAP_TEXT_KEY[key]}_shap_records.jsonl")}
    joined = []
    for sid in ids:
        s = shap[sid]
        rec = records[sid]
        content = [i for i, c in enumerate(rec["is_content"]) if c]
        phi = [rec["word_values"][i][2] for i in content]
        shap_nonzero = sum(v != 0 for v in phi)
        for col, _, _ in TEXT_METRICS:
            values = [s[col]] + [rfem[(v, k)][sid][col] for v in variants for k in K_KEYS]
            na = [v == "NA" for v in values]
            if any(na) and not all(na):
                check(f"{key}_{sid}_{col}_na_consistent", False)
            if not any(na) and not all(finite(v) for v in values):
                check(f"{key}_{sid}_{col}_finite", False)
        row = {"model": key, "sentence_id": sid, "gold_label": s["gold_label"], "prediction": s["prediction"],
               "content_word_count": int(s["content_word_count"]), "rationale_evaluated": int(s["rationale_evaluated"]),
               "original_margin": float(s["original_margin"]), "near_zero_margin": int(abs(float(s["original_margin"])) < 1e-3),
               "shap_runtime_s": float(rec["shap_runtime_seconds"]), "shap_model_evaluations": int(rec["shap_model_evaluations"]),
               "shap_empty_map": int(shap_nonzero == 0), "shap_retained_fraction": shap_nonzero / len(content)}
        for col, _, _ in TEXT_METRICS:
            row[f"shap_{col}"] = s[col]
        for v in variants:
            for k in K_KEYS:
                r = rfem[(v, k)][sid]
                tag = f"{v}_k{k}"
                if r["rationale_evaluated"] != s["rationale_evaluated"] or r["prediction"] != s["prediction"]:
                    check(f"{key}_{sid}_{tag}_alignment", False)
                for col, _, _ in TEXT_METRICS:
                    row[f"{tag}_{col}"] = r[col]
                row[f"{tag}_is_empty"] = int(r["is_empty"])
                row[f"{tag}_retained_fraction"] = float(r["retained_word_fraction"])
                row[f"{tag}_ranking_is_meaningful"] = int(r["ranking_is_meaningful"])
                row[f"{tag}_runtime_s"] = float(r["generation_runtime_s"])
        joined.append(row)
    check(f"{key}_join_complete_500", len(joined) == 500)
    return joined, {"variants": variants}


def join_vision(ids: list[str]) -> list[dict]:
    shap_rows = read_csv(VISION_SHAP_METRICS / "outputs" / "per_image_metrics.csv")
    shap = unique_index(shap_rows, "image_id", "vision_shap")
    check("vision_shap_ids_equal_frozen_in_order", [r["image_id"] for r in shap_rows] == ids)
    summary = unique_index(read_csv(VISION_SHAP_VALUES / "image_summary.csv"), "image_id", "vision_shap_summary")
    arrays = np.load(VISION_SHAP_VALUES / "shap_arrays.npz")
    rfem_rows = read_csv(EXPERIMENTS["clip_vision"] / "outputs" / "metrics" / "per_image_metrics.csv")
    rfem = {}
    for k in K_KEYS:
        sub = [r for r in rfem_rows if r["k"] == k]
        rfem[k] = unique_index(sub, "image_id", f"vision_rfem_k{k}")
        check(f"vision_rfem_k{k}_ids_equal_frozen_in_order", [r["image_id"] for r in sub] == ids)
    joined = []
    for iid in ids:
        s = shap[iid]
        grid = np.asarray(arrays[f"{iid}_patch_shap"]).reshape(-1)
        row = {"model": "clip_vision", "image_id": iid, "shap_runtime_s": float(summary[iid]["runtime_seconds"]),
               "shap_model_evaluations": int(summary[iid]["shap_model_evaluations"]),
               "shap_empty_map": int(not np.any(grid != 0)), "shap_retained_fraction": float(np.count_nonzero(grid) / 49),
               "shap_deletion_auc": s["deletion_auc"], "shap_insertion_auc": s["insertion_auc"], "shap_aopc": s["aopc"],
               "shap_pointing_hit": s["pointing_game_hit"], "shap_pointing_hit_strict": s["pointing_game_hit_no_tolerance"],
               "shap_top_patch": int(s["max_shap_patch_index"])}
        for k in K_KEYS:
            r = rfem[k][iid]
            if abs(float(r["original_score"]) - float(s["original_score"])) > 1e-5:
                check(f"vision_{iid}_original_score_alignment", False)
            for col, _, _ in VISION_METRICS:
                row[f"literal_trdp1_k{k}_{col}"] = r[col]
            row[f"literal_trdp1_k{k}_is_empty"] = int(r["is_empty"])
            row[f"literal_trdp1_k{k}_retained_fraction"] = float(r["retained_patch_fraction"])
            row[f"literal_trdp1_k{k}_ranking_is_meaningful"] = int(r["ranking_is_meaningful"])
            row[f"literal_trdp1_k{k}_top_patch"] = int(r["top_patch_index"])
            row[f"literal_trdp1_k{k}_runtime_s"] = float(r["generation_runtime_s"])
        if not all(finite(v) for kk, v in row.items() if kk.endswith(("_auc", "_aopc", "_hit", "_strict"))):
            check(f"vision_{iid}_finite", False)
        joined.append(row)
    check("vision_join_complete_500", len(joined) == 500)
    return joined


# ── statistics ──────────────────────────────────────────────────────────────
def bootstrap_mean_ci(diff: np.ndarray, strata: np.ndarray | None, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, diff.size, size=(BOOT, diff.size))
        means = diff[idx].mean(axis=1)
    else:
        parts = []
        for s in np.unique(strata):
            members = np.flatnonzero(strata == s)
            parts.append(members[rng.integers(0, members.size, size=(BOOT, members.size))])
        idx = np.concatenate(parts, axis=1)
        means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_rows(model: str, joined: list[dict], metrics, tags: list[tuple[str, str, str]]) -> list[dict]:
    out = []
    for m_index, (col, label, direction) in enumerate(metrics):
        for t_index, (tag, variant, k) in enumerate(tags):
            pairs = [(float(r[f"shap_{col}"]), float(r[f"{tag}_{col}"]), r.get("gold_label"))
                     for r in joined if r[f"shap_{col}"] != "NA"]
            shap = np.asarray([p[0] for p in pairs])
            rfem = np.asarray([p[1] for p in pairs])
            raw = rfem - shap
            improvement = raw if direction == "higher" else -raw
            strata = np.asarray([p[2] for p in pairs]) if model != "clip_vision" else None
            lo, hi = bootstrap_mean_ci(improvement, strata, SEED + 100 * m_index + t_index)
            row = {"model": model, "metric": col, "metric_label": label, "direction": f"{direction} is better",
                   "rfem_variant": variant, "k": k, "role": "sensitivity" if variant == "bert_value_preserving" else "primary",
                   "n_pairs": int(improvement.size), "shap_mean": float(shap.mean()), "rfem_mean": float(rfem.mean()),
                   "rfem_minus_shap_mean": float(raw.mean()),
                   "improvement_definition": "RFEM - SHAP" if direction == "higher" else "SHAP - RFEM",
                   "improvement_mean": float(improvement.mean()), "improvement_ci95_low": lo, "improvement_ci95_high": hi,
                   "improvement_median": float(np.median(improvement)),
                   "share_rfem_better": float(np.mean(improvement > 0)), "share_tied": float(np.mean(improvement == 0)),
                   "share_shap_better": float(np.mean(improvement < 0)),
                   "bootstrap": f"{BOOT} resamples, percentile 95%, " + ("stratified by gold label" if strata is not None else "unstratified"),
                   "ci_excludes_zero": int(lo > 0 or hi < 0)}
            if col.startswith("pointing"):
                both = int(np.sum((shap == 1) & (rfem == 1)))
                shap_only = int(np.sum((shap == 1) & (rfem == 0)))
                rfem_only = int(np.sum((shap == 0) & (rfem == 1)))
                neither = int(np.sum((shap == 0) & (rfem == 0)))
                discordant = shap_only + rfem_only
                p = binomtest(rfem_only, discordant, 0.5).pvalue if discordant else 1.0
                row.update({"hits_both": both, "hits_shap_only": shap_only, "hits_rfem_only": rfem_only,
                            "hits_neither": neither, "mcnemar_exact_p": float(p),
                            "paired_test": "exact McNemar (two-sided binomial on discordant pairs)"})
            out.append(row)
    return out


def headline(joined: list[dict], metrics, tag_prefix: str = "literal_trdp1") -> dict:
    out = {"SHAP": {}}
    for col, _, _ in metrics:
        vals = [float(r[f"shap_{col}"]) for r in joined if r[f"shap_{col}"] != "NA"]
        out["SHAP"][col] = (float(np.mean(vals)), len(vals))
    out["SHAP"]["empty_map_rate"] = (float(np.mean([r["shap_empty_map"] for r in joined])), len(joined))
    out["SHAP"]["retained_fraction"] = (float(np.mean([r["shap_retained_fraction"] for r in joined])), len(joined))
    for k in K_KEYS:
        tag = f"{tag_prefix}_k{k}"
        col_out = {}
        for col, _, _ in metrics:
            vals = [float(r[f"{tag}_{col}"]) for r in joined if r[f"{tag}_{col}"] != "NA"]
            col_out[col] = (float(np.mean(vals)), len(vals))
        col_out["empty_map_rate"] = (float(np.mean([r[f"{tag}_is_empty"] for r in joined])), len(joined))
        col_out["retained_fraction"] = (float(np.mean([r[f"{tag}_retained_fraction"] for r in joined])), len(joined))
        out[f"RFEM K={k}"] = col_out
    return out


# ── tables ──────────────────────────────────────────────────────────────────
ARROW = {"higher": "↑", "lower": "↓"}
TEX_ARROW = {"higher": "$\\uparrow$", "lower": "$\\downarrow$"}
COLUMNS = ["SHAP"] + [f"RFEM K={k}" for k in K_KEYS]


def table_rows(model: str, head: dict, metrics, retained_label: str) -> list[dict]:
    rows = []
    for col, label, direction in metrics:
        rows.append({"model": model, "row": col, "label": f"{label} {ARROW[direction]}", "direction": direction,
                     "n": head["SHAP"][col][1], **{c: head[c][col][0] for c in COLUMNS}})
    rows.append({"model": model, "row": "empty_map_rate", "label": "Empty-map rate", "direction": "diagnostic",
                 "n": 500, **{c: head[c]["empty_map_rate"][0] for c in COLUMNS}})
    rows.append({"model": model, "row": "retained_fraction", "label": retained_label, "direction": "diagnostic",
                 "n": 500, **{c: head[c]["retained_fraction"][0] for c in COLUMNS}})
    return rows


def fmt(v: float, row: str) -> str:
    if row.startswith("pointing") or row == "empty_map_rate":
        return f"{v:.3f}"
    return f"{v:.4f}"


def write_tables(all_rows: list[dict], extra: dict) -> None:
    write_csv(COMP / "summary_tables.csv", all_rows)
    md = ["# SHAP versus RFEM (`literal_trdp1`): headline tables", "",
          "Means over the frozen 500-sample sets (rationale rows over the 468 sentences with an SST reference word). "
          "↑ higher is better, ↓ lower is better. **No best K is selected**: no selection rule was pre-registered. "
          "SHAP empty-map rate and retained fraction use the same definitions as RFEM (a unit is retained when its "
          "attribution is non-zero).", ""]
    tex = ["% generated by comparison/src/build_comparison.py"]
    notes = {
        "bert": ["RFEM BERT uses the executable TRDP1 binary filter; the value-preserving sensitivity variant "
                 "(SPEC_AMENDMENT_01) is reported only in paired_comparisons.csv / FINAL_COMPARISON.md."],
        "clip_text": ["**All 500 CLIP Text RFEM maps are empty at every K** (BOS attention sink): every RFEM column is "
                      "the positional fallback (first content words in sentence order), identical across K, and is not "
                      "RFEM evidence.",
                      f"Deletion AOPC divides by each sentence's own margin; 73 CLIP margins are below 1e-3, so the means "
                      f"are unstable. Medians: SHAP {extra['clip_aopc_median']['SHAP']:.4f}, RFEM (all K) "
                      f"{extra['clip_aopc_median']['RFEM']:.4f}."],
        "clip_vision": ["At K >= 0.3, 99.8-100% of maps are empty: rankings are the patch-index fallback (0, 1, 2, ...) "
                        "and pointing uses patch 0. AOPC = mean drop at 10/20/30/50% of patches."],
    }
    for model in ("bert", "clip_text", "clip_vision"):
        rows = [r for r in all_rows if r["model"] == model]
        header = ["Metric"] + COLUMNS
        if model == "clip_text":
            header = ["Metric", "SHAP"] + [f"RFEM K={k}†" for k in K_KEYS]
        md += [f"## {MODEL_LABEL[model]}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for r in rows:
            md.append(f"| {r['label']} | " + " | ".join(fmt(r[c], r["row"]) for c in COLUMNS) + " |")
        md += [""] + [("† " if model == "clip_text" and i == 0 else "") + n for i, n in enumerate(notes[model])] + [""]
        tex += [f"% {MODEL_LABEL[model]}", "\\begin{tabular}{lrrrrr}", "\\hline",
                "Metric & SHAP & " + " & ".join(f"RFEM $K$={k}" for k in K_KEYS) + " \\\\", "\\hline"]
        for r in rows:
            label = r["label"].replace(" ↑", " " + TEX_ARROW["higher"]).replace(" ↓", " " + TEX_ARROW["lower"])
            label = label.replace(" px", "\\,px")
            tex.append(f"{label} & " + " & ".join(fmt(r[c], r["row"]) for c in COLUMNS) + " \\\\")
        tex += ["\\hline", "\\end{tabular}", ""]
    (COMP / "summary_tables.md").write_text("\n".join(md), encoding="utf-8")
    (COMP / "summary_tables.tex").write_text("\n".join(tex), encoding="utf-8")


# ── runtime ─────────────────────────────────────────────────────────────────
def runtime_rows(text_joined: dict, vision_joined: list[dict]) -> list[dict]:
    rows = []
    shap_text_checks = read_json(TEXT_SHAP_METRICS / "outputs" / "checks.json")
    shap_vis_checks = read_json(VISION_SHAP_METRICS / "outputs" / "checks.json")
    for key, joined in list(text_joined.items()) + [("clip_vision", vision_joined)]:
        rm = read_json(EXPERIMENTS[key] / "outputs" / "metrics" / "metric_checks.json")
        rfem_gen = np.asarray([r["literal_trdp1_k0.0_runtime_s"] for r in joined])
        shap_gen = np.asarray([r["shap_runtime_s"] for r in joined])
        shap_eval = np.asarray([r["shap_model_evaluations"] for r in joined])
        if key == "clip_vision":
            shap_rescore = {"device": shap_vis_checks["device"], "runtime_s": shap_vis_checks["runtime_seconds"],
                            "evaluations": shap_vis_checks["model_evaluations"]}
        else:
            s = shap_text_checks["scoring"][SHAP_TEXT_KEY[key]]
            shap_rescore = {"device": s["device"], "runtime_s": s["runtime_seconds"], "evaluations": s["model_evaluations"]}
        rows.append({"model": key, "stage": "explanation_generation", "method": "SHAP (Partition)",
                     "device": "cuda", "per_sample_mean_s": float(shap_gen.mean()), "per_sample_median_s": float(np.median(shap_gen)),
                     "total_s": float(shap_gen.sum()), "model_evaluations_per_sample_mean": float(shap_eval.mean()),
                     "notes": "per-sample SHAP explanation time and model evaluations from the SHAP run"})
        rows.append({"model": key, "stage": "explanation_generation", "method": "RFEM (all 4 K from one pass)",
                     "device": "cpu", "per_sample_mean_s": float(rfem_gen.mean()), "per_sample_median_s": float(np.median(rfem_gen)),
                     "total_s": float(rfem_gen.sum()), "model_evaluations_per_sample_mean": 1.0,
                     "notes": "one forward pass + rollouts; includes preprocessing, checks and (CLIP text) zero-shot scoring"})
        rows.append({"model": key, "stage": "metric_rescoring", "method": "SHAP evaluation",
                     "device": shap_rescore["device"], "per_sample_mean_s": shap_rescore["runtime_s"] / 500,
                     "per_sample_median_s": "", "total_s": shap_rescore["runtime_s"],
                     "model_evaluations_per_sample_mean": shap_rescore["evaluations"] / 500,
                     "notes": "metric re-scoring only (not part of explanation cost)"})
        rows.append({"model": key, "stage": "metric_rescoring", "method": "RFEM evaluation (4 K + SHAP harness)",
                     "device": rm["scoring"]["device"], "per_sample_mean_s": rm["scoring"]["scoring_runtime_s"] / 500,
                     "per_sample_median_s": "", "total_s": rm["scoring"]["scoring_runtime_s"],
                     "model_evaluations_per_sample_mean": rm["scoring"]["model_evaluations"] / 500,
                     "notes": "metric re-scoring of unique perturbations for all K plus the SHAP reproduction harness"})
    return rows


def main() -> int:
    verify_sources()
    text_ids, image_ids = frozen_text_ids(), frozen_image_ids()
    check("frozen_text_ids_500_unique", len(text_ids) == len(set(text_ids)) == 500)
    check("frozen_image_ids_500_unique", len(image_ids) == len(set(image_ids)) == 500)
    text_joined, text_meta = {}, {}
    for key in ("bert", "clip_text"):
        text_joined[key], text_meta[key] = join_text(key, text_ids)
        write_csv(COMP / "data" / f"per_sample_{key}.csv", text_joined[key])
    vision_joined = join_vision(image_ids)
    write_csv(COMP / "data" / "per_sample_clip_vision.csv", vision_joined)
    check("rationale_subset_identical_bert_clip",
          [r["rationale_evaluated"] for r in text_joined["bert"]] == [r["rationale_evaluated"] for r in text_joined["clip_text"]]
          and sum(r["rationale_evaluated"] for r in text_joined["bert"]) == 468)

    heads = {k: headline(text_joined[k], TEXT_METRICS) for k in ("bert", "clip_text")}
    heads["clip_vision"] = headline(vision_joined, VISION_METRICS)
    all_rows = (table_rows("bert", heads["bert"], TEXT_METRICS, "Mean retained-word fraction")
                + table_rows("clip_text", heads["clip_text"], TEXT_METRICS, "Mean retained-word fraction")
                + table_rows("clip_vision", heads["clip_vision"], VISION_METRICS, "Mean retained-patch fraction"))
    clip_aopc_median = {"SHAP": float(np.median([float(r["shap_deletion_aopc"]) for r in text_joined["clip_text"]])),
                        "RFEM": float(np.median([float(r["literal_trdp1_k0.0_deletion_aopc"]) for r in text_joined["clip_text"]]))}
    write_tables(all_rows, {"clip_aopc_median": clip_aopc_median})
    # cross-check against each experiment's own audited summaries
    mismatch = []
    for key in ("bert", "clip_text", "clip_vision"):
        own = {float(r["k"]): r for r in read_csv(EXPERIMENTS[key] / "outputs" / "metrics" / "summary_by_k.csv")
               if r["variant"] == "literal_trdp1"}
        for r in [x for x in all_rows if x["model"] == key]:
            for k in K_KEYS:
                src_col = {"empty_map_rate": "empty_map_rate",
                           "retained_fraction": "retained_word_fraction_mean" if key != "clip_vision" else "retained_patch_fraction_mean"}.get(r["row"], r["row"])
                if abs(float(own[float(k)][src_col]) - r[f"RFEM K={k}"]) > 1e-12:
                    mismatch.append((key, r["row"], k))
    check("headline_equals_experiment_summaries", not mismatch, mismatch)
    shap_ref_mismatch = []
    tref = read_json(TEXT_SHAP_METRICS / "outputs" / "checks.json")
    for key in ("bert", "clip_text"):
        ref = {r["Metric"]: r for r in read_csv(TEXT_SHAP_METRICS / "outputs" / "comparison_table.csv")}
        col = "BERT" if key == "bert" else "CLIP"
        for r in [x for x in all_rows if x["model"] == key and x["direction"] != "diagnostic"]:
            name = next(n for n in ref if n.lower().startswith(r["label"].split(" ↑")[0].split(" ↓")[0].lower()[:12]))
            if abs(float(ref[name][col]) - r["SHAP"]) > 1e-12:
                shap_ref_mismatch.append((key, r["row"]))
    vref = read_json(VISION_SHAP_METRICS / "outputs" / "checks.json")["summary"]
    for row, src in (("deletion_auc", "deletion_auc"), ("insertion_auc", "insertion_auc"), ("aopc", "aopc"),
                     ("pointing_hit", "pointing_game"), ("pointing_hit_strict", "pointing_game_no_tolerance")):
        mine = next(x["SHAP"] for x in all_rows if x["model"] == "clip_vision" and x["row"] == row)
        if abs(mine - vref[src]) > 1e-12:
            shap_ref_mismatch.append(("clip_vision", row))
    check("shap_column_equals_published_shap_tables", not shap_ref_mismatch, shap_ref_mismatch)

    paired = []
    for key in ("bert", "clip_text"):
        tags = [(f"literal_trdp1_k{k}", "literal_trdp1", k) for k in K_KEYS]
        if "bert_value_preserving" in text_meta[key]["variants"]:
            tags += [(f"bert_value_preserving_k{k}", "bert_value_preserving", k) for k in K_KEYS]
        paired += paired_rows(key, text_joined[key], TEXT_METRICS, tags)
    paired += paired_rows("clip_vision", vision_joined, VISION_METRICS, [(f"literal_trdp1_k{k}", "literal_trdp1", k) for k in K_KEYS])
    for p in paired:
        p["note"] = ("all RFEM maps empty: positional fallback" if p["model"] == "clip_text" else
                     "K>=0.3: patch-index fallback (99.8-100% empty)" if p["model"] == "clip_vision" and p["k"] != "0.0" else "")
    write_csv(COMP / "paired_comparisons.csv", paired)
    check("paired_rows_finite", all(finite(p["improvement_mean"]) and finite(p["improvement_ci95_low"])
                                    and finite(p["improvement_ci95_high"]) for p in paired))
    check("paired_n_matches_subsets", all(p["n_pairs"] == (468 if p["metric"].startswith("rationale") else 500) for p in paired))

    runtime = runtime_rows(text_joined, vision_joined)
    write_csv(COMP / "data" / "runtime_comparison.csv", runtime)

    result = {"all_checks_passed": all(CHECKS.values()), "checks": CHECKS, "details": DETAILS,
              "counts": {"text_sentences": 500, "images": 500, "rationale_sentences": 468,
                         "headline_rows": len(all_rows), "paired_rows": len(paired)},
              "bootstrap": {"resamples": BOOT, "seed": SEED, "interval": "percentile 95%",
                            "text": "stratified by gold label (as the SHAP project)", "vision": "unstratified"},
              "sign_convention": "improvement = RFEM - SHAP (higher-is-better) or SHAP - RFEM (lower-is-better); "
                                 "positive means RFEM better",
              "clip_text_aopc_median": clip_aopc_median, "created_utc": utc_now(),
              "build_stage_only": "final test/audit gates are added by comparison/src/finalize_checks.py"}
    write_json(COMP / "logs" / "build_checks.json", result)
    failed = [k for k, v in CHECKS.items() if not v]
    print(f"{len(CHECKS)} build checks, failed: {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
