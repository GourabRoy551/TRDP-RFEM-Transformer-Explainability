"""Does Meghna's special-token fix make our TRDP1 RFEM better?

Three pipelines are run on the same ten TRDP1 sentences at every K:

* ``ours``        - the original TRDP1 RFEM (mu/sigma over the full T x T rollout);
* ``ours_fixed``  - the same pipeline, with mu/sigma over the content square only
                    (special tokens [CLS]/[SEP] excluded, as Meghna suggested);
* ``meghna``      - Meghna's supplied pipeline (K=0 exact, K>0 sigma-extended).

"Better" is measured with the masking test used by the BERT SHAP project
(``bert_shap/src/evaluate_faithfulness.py``): rank words by score, then

* comprehensiveness drop - mask the top words; a larger drop is better;
* sufficiency gap        - keep only the top words; a smaller gap is better;

for the top 10, 20, 30 and 50 percent of content words.  The decision score is
the predicted class's margin (positive logit minus negative logit, sign-flipped
for NEG).  RFEM gives many words a score of exactly zero, so ties are broken at
random and the metrics are averaged over every distinct tie-break.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import random
import string
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import BertForSequenceClassification, BertTokenizer


PROJECT = Path(__file__).resolve().parents[1]
PARENT = PROJECT.parent
BASE_RUNNER = PARENT / "src" / "run_simple_comparison.py"
CONTROLLED_RUNNER = (
    PARENT / "controlled_content_statistics_ablation" / "src" / "run_controlled_ablation.py"
)
DUAL_RUNNER = PARENT / "dual_rfem_k_sweep" / "src" / "run_dual_comparison_k_sweep.py"
DUAL_RUN = PARENT / "dual_rfem_k_sweep" / "outputs" / "dual_k_sweep_20261014T083019Z"
SHAP_FAITHFULNESS = (
    PARENT.parent / "bert_shap" / "outputs" / "evaluation" / "modular_s1_s10" / "faithfulness.csv"
)
MODEL_NAME = "textattack/bert-base-uncased-SST-2"
K_VALUES = (0.0, 0.3, 0.5, 1.0)
FRACTIONS = (0.1, 0.2, 0.3, 0.5)
TIE_DRAWS = 50
RANDOM_DRAWS = 50
SEED = 42

VARIANTS = ("ours", "ours_fixed", "meghna")
LABELS = {
    "ours": "Ours (original)",
    "ours_fixed": "Ours + special-token fix",
    "meghna": "Meghna's pipeline",
}
COLORS = {"ours": "#4472C4", "ours_fixed": "#D16B28", "meghna": "#2E8B57"}
SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[MASK]"}

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def word_groups(tokens: list[str]) -> list[tuple[str, list[int]]]:
    """Same word grouping as bert_shap/src/token_aggregation.py:wordpiece_groups."""
    groups: list[tuple[str, list[int]]] = []
    for index, token in enumerate(tokens):
        if token.upper() in SPECIAL_TOKENS or all(c in string.punctuation for c in token):
            continue
        if token.startswith("##") and groups:
            word, indices = groups[-1]
            groups[-1] = (word + token[2:], [*indices, index])
        else:
            groups.append((token, [index]))
    return groups


class MarginModel:
    """Positive-minus-negative logit for batches of equal-length token ids."""

    def __init__(self, model, mask_id: int, attention_mask: torch.Tensor):
        self.model = model
        self.mask_id = mask_id
        self.attention_mask = attention_mask

    @torch.no_grad()
    def margins(self, input_ids: torch.Tensor) -> np.ndarray:
        mask = self.attention_mask.expand(input_ids.shape[0], -1)
        logits = self.model(input_ids=input_ids, attention_mask=mask).logits
        return (logits[:, 1] - logits[:, 0]).float().cpu().numpy()

    def masked(self, input_ids: torch.Tensor, positions_per_row: list[list[int]]) -> torch.Tensor:
        batch = input_ids.repeat(len(positions_per_row), 1)
        for row, positions in enumerate(positions_per_row):
            if positions:
                batch[row, positions] = self.mask_id
        return batch


def evaluate_rankings(
    margin_model: MarginModel,
    input_ids: torch.Tensor,
    groups: list[tuple[str, list[int]]],
    rankings: list[tuple[int, ...]],
    direction: float,
    original_score: float,
) -> np.ndarray:
    """Return [ranking, fraction, (comprehensiveness drop, sufficiency gap)]."""
    content = [index for _, indices in groups for index in indices]
    remove_rows: list[list[int]] = []
    keep_rows: list[list[int]] = []
    for ranking in rankings:
        for fraction in FRACTIONS:
            count = min(len(ranking), max(1, math.ceil(fraction * len(ranking))))
            selected = [index for group in ranking[:count] for index in groups[group][1]]
            remove_rows.append(selected)
            keep_rows.append([index for index in content if index not in selected])
    removed = direction * margin_model.margins(margin_model.masked(input_ids, remove_rows))
    kept = direction * margin_model.margins(margin_model.masked(input_ids, keep_rows))
    metrics = np.stack([original_score - removed, original_score - kept], axis=-1)
    return metrics.reshape(len(rankings), len(FRACTIONS), 2)


def tie_broken_rankings(word_scores: np.ndarray, rng: np.random.Generator) -> Counter:
    """Distinct rankings (score descending, random among ties) with their frequency."""
    counts: Counter = Counter()
    for _ in range(TIE_DRAWS):
        order = np.lexsort((rng.random(len(word_scores)), -word_scores))
        counts[tuple(int(value) for value in order)] += 1
    return counts


def expected_metrics(margin_model, input_ids, groups, rankings: Counter, direction, original_score):
    keys = list(rankings)
    weights = np.array([rankings[key] for key in keys], dtype=float)
    metrics = evaluate_rankings(margin_model, input_ids, groups, keys, direction, original_score)
    return np.tensordot(weights / weights.sum(), metrics, axes=1)


def load_shap_reference() -> dict[str, float] | None:
    if not SHAP_FAITHFULNESS.exists():
        return None
    rows = list(csv.DictReader(SHAP_FAITHFULNESS.open(encoding="utf-8")))
    return {
        "comprehensiveness_drop": float(np.mean([float(r["comprehensiveness_drop"]) for r in rows])),
        "sufficiency_gap": float(np.mean([float(r["sufficiency_gap"]) for r in rows])),
        "rows": rows,
    }


def check_against_shap(margin_model_for, shap_rows) -> float:
    """Re-score SHAP's own selections with our masking; returns the max margin difference."""
    worst = 0.0
    for row in shap_rows:
        margin_model, input_ids = margin_model_for[row["sentence_id"]]
        positions = [int(value) for value in row["selected_feature_indices"].split()]
        margin = float(margin_model.margins(margin_model.masked(input_ids, [positions]))[0])
        worst = max(worst, abs(margin - float(row["comprehensiveness_margin"])))
    return worst


def check_against_dual_run(token_rows: list[dict]) -> float | None:
    """Compare our token scores with the earlier dual K-sweep CSV."""
    path = DUAL_RUN / "token_scores_by_comparison_and_k.csv"
    if not path.exists():
        return None
    previous = {}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        key = (row["sentence_id"], row["k"], int(row["token_position"]))
        if row["comparison"] == "full_pipeline":
            previous[("ours",) + key] = float(row["left_native_score"])
            previous[("meghna",) + key] = float(row["right_native_score"])
        else:
            previous[("ours_fixed",) + key] = float(row["right_native_score"])
    worst = 0.0
    for row in token_rows:
        key = (row["variant"], row["sentence_id"], row["k"], int(row["token_position"]))
        if key in previous:
            worst = max(worst, abs(previous[key] - float(row["score"])))
    return worst


def save_sentence_figure(
    path: Path, *, dual, sentence_id: str, text: str, gold: str, prediction: str,
    probability: float, tokens: list[str], rows: list[dict],
) -> None:
    """Per-sentence K-sweep in the same bar-chart style as the dual K-sweep figures."""
    display = [
        index for index, token in enumerate(tokens)
        if token not in dual.SPECIAL_TOKENS and token not in dual.PUNCTUATION
    ]
    labels = [dual.clean_token(tokens[index]) for index in display]
    figure, axes = plt.subplots(len(K_VALUES), len(VARIANTS), figsize=(34, 23), facecolor="white")
    token_string = "  ".join(f"{index}:{token}" for index, token in enumerate(tokens))
    figure.suptitle(f"{sentence_id} - our pipeline with and without Meghna's special-token fix",
                    fontsize=20, fontweight="bold", y=0.992)
    figure.text(0.5, 0.970, text, ha="center", fontsize=12.5)
    figure.text(0.5, 0.949, f"Gold: {gold} | Prediction: {prediction} ({probability:.8f}) | "
                f"T={len(tokens)} | H=12 | K={{0.0, 0.3, 0.5, 1.0}}",
                ha="center", fontsize=9.6, color="#374151")
    figure.text(0.5, 0.931, f"Tokenizer positions - {token_string}", ha="center", fontsize=7.8,
                color="#5B6472")
    titles = {
        "ours": "OURS (ORIGINAL): FULL T x T STATISTICS",
        "ours_fixed": "OURS + FIX: CONTENT-SQUARE STATISTICS",
        "meghna": "MEGHNA SUPPLIED PIPELINE (reference)",
    }
    for column, variant in enumerate(VARIANTS):
        figure.text(0.06 + (column + 0.5) * 0.925 / len(VARIANTS), 0.905, titles[variant],
                    ha="center", fontsize=13, fontweight="bold", color=COLORS[variant])
        for row_index, row in enumerate(rows):
            dual.add_panel(
                axes[row_index, column], values=row["scores"][variant][display], labels=labels,
                positions=display, color=COLORS[variant], method=LABELS[variant], k=row["k"],
                thresholds=row["thresholds"][variant],
            )
    figure.text(0.5, 0.012, "Left and middle differ only in which cells define mu and sigma. "
                "Meghna's pipeline: K=0 exact; K>0 changes only its sigma multiplier.",
                ha="center", fontsize=9.0, color="#4B5563")
    figure.subplots_adjust(left=0.06, right=0.985, top=0.875, bottom=0.045, hspace=0.55, wspace=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def save_summary_figure(path: Path, summary: dict, random_metrics, shap) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    panels = (
        ("comprehensiveness_drop", "Comprehensiveness drop\n(mask the top words - higher is better)"),
        ("sufficiency_gap", "Sufficiency gap\n(keep only the top words - lower is better)"),
    )
    for metric_index, (ax, (metric, title)) in enumerate(zip(axes, panels)):
        for variant in VARIANTS:
            values = [summary[(variant, k)][metric] for k in K_VALUES]
            ax.plot(K_VALUES, values, marker="o", linewidth=2.4, markersize=7,
                    color=COLORS[variant], label=LABELS[variant])
        ax.axhline(random_metrics[metric_index], color="#8A8F98", linestyle=":", linewidth=2,
                   label="Random words")
        if shap is not None:
            ax.axhline(shap[metric], color="#222222", linestyle="--", linewidth=1.6, label="SHAP")
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("K", fontsize=12)
        ax.set_xticks(K_VALUES)
        ax.tick_params(labelsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Decision-score change (logit margin)", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=5, fontsize=11, frameon=False)
    figure.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.24, wspace=0.22)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def write_report(path: Path, summary, random_metrics, shap, word_rows, checks) -> None:
    lines = [
        "# Does Meghna's special-token fix improve our RFEM?",
        "",
        "Ten TRDP1 sentences, K = 0.0, 0.3, 0.5, 1.0. Same masking test as the BERT SHAP project.",
        "Comprehensiveness drop: mask the top-ranked words (higher = better).",
        "Sufficiency gap: keep only the top-ranked words (lower = better).",
        "Both are averaged over the 10 sentences and over the top 10/20/30/50% of words.",
        "",
        "| K | Pipeline | Avg. words kept | Comprehensiveness drop | Sufficiency gap |",
        "|---:|---|---:|---:|---:|",
    ]
    for k in K_VALUES:
        for variant in VARIANTS:
            entry = summary[(variant, k)]
            lines.append(
                f"| {k:.1f} | {LABELS[variant]} | {entry['retained']:.1f} | "
                f"{entry['comprehensiveness_drop']:.3f} | {entry['sufficiency_gap']:.3f} |"
            )
    lines += [
        f"| - | Random words | - | {random_metrics[0]:.3f} | {random_metrics[1]:.3f} |",
    ]
    if shap is not None:
        lines.append(f"| - | SHAP | - | {shap['comprehensiveness_drop']:.3f} | {shap['sufficiency_gap']:.3f} |")
    lines += ["", "## Top words at K = 0", "", "| Sentence | " + " | ".join(LABELS[v] for v in VARIANTS) + " |",
              "|---|" + "---|" * len(VARIANTS)]
    by_key = {(row["sentence_id"], row["variant"]): row for row in word_rows if row["k"] == "0.0"}
    for sentence_id in sorted({row["sentence_id"] for row in word_rows}, key=lambda s: int(s[1:])):
        cells = [by_key[(sentence_id, v)]["top3_words"] or "(none)" for v in VARIANTS]
        lines.append(f"| {sentence_id} | " + " | ".join(cells) + " |")
    lines += ["", "## Checks", ""]
    lines += [f"- {text}" for text in checks]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to verify Meghna's exact K=0 implementation")
    base = load_module("rfem_base_runner", BASE_RUNNER)
    controlled = load_module("rfem_controlled_runner", CONTROLLED_RUNNER)
    dual = load_module("rfem_dual_runner", DUAL_RUNNER)
    base.verify_sources()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or PROJECT / "outputs" / f"run_{timestamp}").resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda")

    sentences, ours = base.load_trdp1_contract()
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, output_attentions=True, attn_implementation="eager",
        use_safetensors=False, local_files_only=True,
    ).to(device)
    model.eval()
    exact_meghna = base.load_meghna_class()()
    exact_meghna.model = model

    token_rows: list[dict] = []
    word_rows: list[dict] = []
    metric_rows: list[dict] = []
    random_all: list[np.ndarray] = []
    margin_model_for: dict = {}

    for sentence_id, text, gold in sentences:
        encoded = tokenizer(text, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output_model = model(**inputs, output_attentions=True, return_dict=True)
        logits = output_model.logits[0]
        prediction = "POS" if int(logits.argmax().item()) == 1 else "NEG"
        direction = 1.0 if prediction == "POS" else -1.0
        original_score = direction * float((logits[1] - logits[0]).item())

        margin_model = MarginModel(model, tokenizer.mask_token_id, inputs["attention_mask"])
        margin_model_for[sentence_id] = (margin_model, inputs["input_ids"])
        groups = word_groups(tokens)

        head_rollouts, _ = ours["rfem_per_head_rollout"](output_model.attentions)
        base.expose_attention_getters(model, output_model.attentions)
        meghna_base = base.meghna_diagnostics(output_model.attentions, inputs["attention_mask"])

        random_rankings = Counter(
            tuple(int(v) for v in rng.permutation(len(groups))) for _ in range(RANDOM_DRAWS)
        )
        random_metrics = expected_metrics(
            margin_model, inputs["input_ids"], groups, random_rankings, direction, original_score
        )
        random_all.append(random_metrics)

        figure_rows: list[dict] = []
        for k in K_VALUES:
            with contextlib.redirect_stdout(io.StringIO()):
                masks, _, _, ours_thresholds = ours["rfem_k_sigma_filter"](head_rollouts, k=k)
                ours_map, _ = ours["rfem_aggregate_heads_weighted"](masks, head_rollouts)
                fixed_masks, _, _, fixed_thresholds = controlled.content_statistics_filter(
                    head_rollouts, k=k
                )
                fixed_map, _ = ours["rfem_aggregate_heads_weighted"](fixed_masks, head_rollouts)
            meghna_row, meghna_diag = dual.meghna_parameterized(meghna_base, k)
            if k == 0.0:
                with torch.no_grad():
                    exact = exact_meghna.generate_rfem(
                        inputs["input_ids"], inputs["attention_mask"]
                    ).squeeze(0)
                if not torch.allclose(meghna_row, exact, atol=1e-7, rtol=1e-6):
                    raise RuntimeError(f"K=0 Meghna score mismatch for {sentence_id}")

            scores_by_variant = {
                "ours": ours_map[0].detach().cpu().numpy(),
                "ours_fixed": fixed_map[0].detach().cpu().numpy(),
                "meghna": meghna_row.detach().cpu().numpy(),
            }
            figure_rows.append({
                "k": k,
                "scores": scores_by_variant,
                "thresholds": {
                    "ours": ours_thresholds,
                    "ours_fixed": fixed_thresholds,
                    "meghna": meghna_diag["thresholds"],
                },
            })
            for variant, scores in scores_by_variant.items():
                for _, indices in groups:
                    for index in indices:
                        token_rows.append({
                            "variant": variant, "sentence_id": sentence_id, "k": f"{k:.1f}",
                            "token_position": index, "token": tokens[index],
                            "score": f"{float(scores[index]):.10f}",
                        })
                word_scores = np.array([float(scores[indices].sum()) for _, indices in groups])
                order = [i for i in np.argsort(-word_scores, kind="stable") if word_scores[i] > 0]
                word_rows.append({
                    "variant": variant, "sentence_id": sentence_id, "k": f"{k:.1f}",
                    "retained_words": len(order),
                    "content_words": len(groups),
                    "top3_words": ", ".join(groups[i][0] for i in order[:3]),
                    "all_retained_words": ", ".join(
                        f"{groups[i][0]} ({word_scores[i] / word_scores[order[0]]:.2f})" for i in order
                    ),
                })
                rankings = tie_broken_rankings(word_scores, rng)
                metrics = expected_metrics(
                    margin_model, inputs["input_ids"], groups, rankings, direction, original_score
                )
                for fraction_index, fraction in enumerate(FRACTIONS):
                    metric_rows.append({
                        "variant": variant, "sentence_id": sentence_id, "gold_label": gold,
                        "prediction": prediction, "k": f"{k:.1f}", "fraction": fraction,
                        "retained_words": len(order), "content_words": len(groups),
                        "distinct_tie_breaks": len(rankings),
                        "original_decision_score": f"{original_score:.6f}",
                        "comprehensiveness_drop": f"{metrics[fraction_index, 0]:.6f}",
                        "sufficiency_gap": f"{metrics[fraction_index, 1]:.6f}",
                        "random_comprehensiveness_drop": f"{random_metrics[fraction_index, 0]:.6f}",
                        "random_sufficiency_gap": f"{random_metrics[fraction_index, 1]:.6f}",
                    })
        save_sentence_figure(
            output / "figures" / f"{sentence_id}_three_pipelines_k_sweep.png",
            dual=dual, sentence_id=sentence_id, text=text, gold=gold, prediction=prediction,
            probability=float(torch.softmax(logits, dim=-1).max().item()),
            tokens=tokens, rows=figure_rows,
        )
        print(f"completed {sentence_id}")

    summary = {}
    for variant in VARIANTS:
        for k in K_VALUES:
            subset = [r for r in metric_rows if r["variant"] == variant and float(r["k"]) == k]
            words = [r for r in word_rows if r["variant"] == variant and float(r["k"]) == k]
            summary[(variant, k)] = {
                "comprehensiveness_drop": float(np.mean([float(r["comprehensiveness_drop"]) for r in subset])),
                "sufficiency_gap": float(np.mean([float(r["sufficiency_gap"]) for r in subset])),
                "retained": float(np.mean([r["retained_words"] for r in words])),
            }
    random_mean = np.mean(np.stack(random_all), axis=(0, 1))
    shap = load_shap_reference()

    checks = ["Meghna's pipeline at K=0 matches her unchanged source function for all sentences."]
    dual_difference = check_against_dual_run(token_rows)
    if dual_difference is not None:
        checks.append(f"Token scores match the earlier dual K-sweep run (max abs difference {dual_difference:.2e}).")
    if shap is not None:
        shap_difference = check_against_shap(margin_model_for, shap["rows"])
        checks.append(
            "Our masking reproduces the SHAP project's masked margins "
            f"(max abs difference {shap_difference:.2e} over {len(shap['rows'])} cases)."
        )
    else:
        checks.append(f"SHAP reference not found at {SHAP_FAITHFULNESS}; SHAP line omitted.")
    checks.append(f"Ties broken with {TIE_DRAWS} random draws; random baseline uses {RANDOM_DRAWS} permutations; seed {SEED}.")

    write_csv(output / "token_scores.csv", token_rows)
    write_csv(output / "words_by_pipeline.csv", word_rows)
    write_csv(output / "faithfulness_by_sentence.csv", metric_rows)
    write_csv(output / "faithfulness_summary.csv", [
        {"variant": v, "label": LABELS[v], "k": f"{k:.1f}",
         "avg_retained_words": f"{summary[(v, k)]['retained']:.2f}",
         "comprehensiveness_drop": f"{summary[(v, k)]['comprehensiveness_drop']:.4f}",
         "sufficiency_gap": f"{summary[(v, k)]['sufficiency_gap']:.4f}"}
        for k in K_VALUES for v in VARIANTS
    ])
    save_summary_figure(output / "faithfulness_summary.png", summary, random_mean, shap)
    write_report(output / "REPORT.md", summary, random_mean, shap, word_rows, checks)
    (output / "run_metadata.json").write_text(json.dumps({
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME, "device": "cuda",
        "sentences": [s[0] for s in sentences], "k_values": list(K_VALUES),
        "fractions": list(FRACTIONS), "tie_draws": TIE_DRAWS, "random_draws": RANDOM_DRAWS,
        "seed": SEED, "checks": checks,
    }, indent=2), encoding="utf-8")
    print("\n".join(checks))
    print(f"outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
