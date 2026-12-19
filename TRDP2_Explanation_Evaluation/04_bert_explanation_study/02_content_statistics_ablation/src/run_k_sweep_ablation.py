"""Controlled RFEM content-statistics ablation for the TRDP1 K sweep."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import BertForSequenceClassification, BertTokenizer

from run_controlled_ablation import (
    MODEL_NAME,
    PUNCTUATION,
    SOURCE,
    SPECIAL_TOKENS,
    clean_token,
    content_statistics_filter,
    load_trdp1_contract,
    relative,
    sha256,
)


ROOT = Path(__file__).resolve().parents[1]
K_VALUES = (0.0, 0.3, 0.5, 1.0)
ORIGINAL_COLOR = "#4472C4"
MODIFIED_COLOR = "#C86B2A"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sentence-ids", help="Optional comma-separated subset, e.g. S1,S2")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compact(value: float) -> str:
    magnitude = abs(value)
    if magnitude and (magnitude < 1e-4 or magnitude >= 1e4):
        return f"{value:.3e}"
    return f"{value:.5f}"


def add_bar_panel(
    ax,
    *,
    scores: np.ndarray,
    labels: list[str],
    positions: list[int],
    color: str,
    method: str,
    k: float,
    thresholds: torch.Tensor,
) -> None:
    rel = relative(scores)
    y = np.arange(len(labels))
    retained = int((scores > 0).sum())
    top = int(np.argmax(scores)) if retained else None
    ax.barh(y, rel, color=color, height=0.67)
    ax.set_xlim(0, 1.44)
    ax.set_yticks(y, [f"{position}: {label}" for position, label in zip(positions, labels)])
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.4)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.set_xlabel("Relative score", fontsize=8.8)
    threshold_min = float(thresholds.min().item())
    threshold_max = float(thresholds.max().item())
    top_text = (
        f"position {positions[top]} '{labels[top]}' (native={compact(float(scores[top]))})"
        if top is not None else "none (all displayed scores are zero)"
    )
    ax.set_title(
        f"{method} | K={k:.1f} | retained {retained}/{len(labels)} | top: {top_text}\n"
        f"12 head thresholds τₕ range: [{compact(threshold_min)}, {compact(threshold_max)}]",
        fontsize=10.2, fontweight="bold", color=color, pad=8,
    )
    for row_index, (native, value) in enumerate(zip(scores, rel)):
        ax.text(max(float(value) + 0.015, 0.02), row_index,
                f"{compact(float(native))} | {value:.2f}",
                va="center", ha="left", fontsize=7.3, color="#202633")


def save_k_sweep_figure(
    *,
    sentence_id: str,
    text: str,
    gold: str,
    prediction: str,
    probability: float,
    tokens: list[str],
    positions: list[int],
    labels: list[str],
    results: list[dict],
    output: Path,
) -> None:
    height = max(22.0, 0.48 * len(labels) + 17.0)
    fig, axes = plt.subplots(4, 2, figsize=(24, height), facecolor="white")
    fig.subplots_adjust(top=0.84, bottom=0.045, left=0.07, right=0.985, hspace=0.66, wspace=0.13)
    fig.suptitle(f"{sentence_id} — controlled RFEM K sweep", fontsize=21,
                 fontweight="bold", color="#15233B", y=0.975)
    fig.text(0.5, 0.949, text, ha="center", va="center", fontsize=13)
    fig.text(
        0.5, 0.925,
        f"Gold: {gold}  |  Prediction: {prediction}  |  probability: {probability:.8f}  |  "
        f"T={len(tokens)}  |  H=12  |  only the μₕ/σₕ statistics region changes",
        ha="center", va="center", fontsize=10.8, color="#333333",
    )
    token_string = "  ".join(f"{index}:{token}" for index, token in enumerate(tokens))
    fig.text(0.5, 0.904, f"Tokenizer positions — {token_string}",
             ha="center", va="center", fontsize=8.7, color="#4B5563")
    fig.text(0.27, 0.868, "ORIGINAL TRDP1: full T×T statistics",
             ha="center", fontsize=13.5, fontweight="bold", color=ORIGINAL_COLOR)
    fig.text(0.755, 0.868, "TRDP1 + MEGHNA: content-square statistics",
             ha="center", fontsize=13.5, fontweight="bold", color=MODIFIED_COLOR)

    for row_index, result in enumerate(results):
        add_bar_panel(
            axes[row_index, 0], scores=result["original_scores"], labels=labels,
            positions=positions, color=ORIGINAL_COLOR, method="Original",
            k=result["k"], thresholds=result["original_thresholds"],
        )
        add_bar_panel(
            axes[row_index, 1], scores=result["modified_scores"], labels=labels,
            positions=positions, color=MODIFIED_COLOR, method="Content statistics",
            k=result["k"], thresholds=result["modified_thresholds"],
        )
    fig.text(
        0.5, 0.012,
        "Bar labels: native score | relative score. Layers, row normalization, rollout order, ≥ operator, head weights and aggregation are identical on both sides.",
        ha="center", va="bottom", fontsize=9.4, color="#4B5563",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(path: Path, rows: list[dict]) -> None:
    lines = [
        "# Controlled RFEM content-statistics K sweep",
        "",
        "## Experiment",
        "",
        "The same ten TRDP1 sentences were tested at K = 0.0, 0.3, 0.5 and 1.0. Both sides use the same 12-layer row-normalized rollout, ≥ filter, head weights, aggregation and `[CLS]`-row read-out. Only the cells used for μₕ and σₕ differ.",
        "",
        "Original: μₕ and σₕ use the complete T × T rollout matrix.",
        "",
        "Modified: μₕ and σₕ use only the content square C × C, excluding `[CLS]` and `[SEP]`.",
        "",
        "The threshold is τₕ = μₕ + Kσₕ.",
        "",
        "## Aggregate results",
        "",
        "| K | Original average retained | Modified average retained | Top token changed |",
        "|---:|---:|---:|---:|",
    ]
    for k in K_VALUES:
        subset = [row for row in rows if float(row["k"]) == k]
        original_average = np.mean([int(row["original_retained"]) for row in subset])
        modified_average = np.mean([int(row["modified_retained"]) for row in subset])
        changed = sum(row["same_top_token"] == "no" for row in subset)
        lines.append(f"| {k:.1f} | {original_average:.2f} | {modified_average:.2f} | {changed}/10 |")
    lines.extend([
        "",
        "## Sentence-level results",
        "",
        "| Sentence | K | Original retained | Modified retained | Original top | Modified top | Same top? |",
        "|---|---:|---:|---:|---|---|---|",
    ])
    for row in rows:
        original_top = (
            "none" if row["original_top_token"] == "none"
            else f"`{row['original_top_token']}` (pos {row['original_top_position']})"
        )
        modified_top = (
            "none" if row["modified_top_token"] == "none"
            else f"`{row['modified_top_token']}` (pos {row['modified_top_position']})"
        )
        lines.append(
            f"| {row['sentence_id']} | {float(row['k']):.1f} | "
            f"{row['original_retained']}/{row['displayed_tokens']} | "
            f"{row['modified_retained']}/{row['displayed_tokens']} | "
            f"{original_top} | {modified_top} | "
            f"{row['same_top_token']} |"
        )
    lines.extend([
        "",
        "## Reading the sweep",
        "",
        "Increasing K raises the threshold because a larger multiple of σₕ is added to μₕ. Therefore, fewer entries normally survive. The controlled comparison shows whether content-only calibration continues to recover content tokens as the threshold becomes stricter.",
        "",
        "These plots describe attention-rollout selection, not causal faithfulness. The copied TRDP1 source remains unchanged; the alternative statistics filter exists only in this separate experiment runner.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or ROOT / "outputs" / f"controlled_k_sweep_{timestamp}").resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty output directory: {output}")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    sentences, functions = load_trdp1_contract()
    if args.sentence_ids:
        selected = {item.strip() for item in args.sentence_ids.split(",") if item.strip()}
        sentences = [item for item in sentences if item[0] in selected]
    if not sentences:
        raise ValueError("No sentences selected")

    device = torch.device("cuda")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, output_attentions=True, attn_implementation="eager",
        use_safetensors=False, local_files_only=True,
    ).to(device)
    model.eval()

    summary_rows: list[dict] = []
    token_rows: list[dict] = []
    head_rows: list[dict] = []
    for sentence_id, text, gold_label in sentences:
        encoded = tokenizer(text, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            model_output = model(**inputs, output_attentions=True, return_dict=True)
        if model_output.attentions is None:
            raise RuntimeError("Model did not return attention tensors")
        rollouts, _ = functions["rfem_per_head_rollout"](model_output.attentions)
        positions = [
            index for index, token in enumerate(tokens)
            if token not in SPECIAL_TOKENS and token not in PUNCTUATION
        ]
        labels = [clean_token(tokens[index]) for index in positions]
        prediction_index = int(model_output.logits.argmax(dim=-1).item())
        prediction = "POS" if prediction_index == 1 else "NEG"
        probability = float(torch.softmax(model_output.logits, dim=-1)[0, prediction_index].item())

        sentence_results: list[dict] = []
        for k in K_VALUES:
            with contextlib.redirect_stdout(io.StringIO()):
                original_masks, original_means, original_stds, original_thresholds = functions["rfem_k_sigma_filter"](
                    rollouts, k=k
                )
                modified_masks, modified_means, modified_stds, modified_thresholds = content_statistics_filter(
                    rollouts, k=k
                )
                original_map, original_weights = functions["rfem_aggregate_heads_weighted"](
                    original_masks, rollouts
                )
                modified_map, modified_weights = functions["rfem_aggregate_heads_weighted"](
                    modified_masks, rollouts
                )
            if not torch.equal(original_weights, modified_weights):
                raise RuntimeError(f"Head weights changed unexpectedly for {sentence_id}, K={k}")
            original_scores = original_map[0, positions].detach().cpu().numpy()
            modified_scores = modified_map[0, positions].detach().cpu().numpy()
            original_retained = int((original_scores > 0).sum())
            modified_retained = int((modified_scores > 0).sum())
            original_top = int(np.argmax(original_scores)) if original_retained else None
            modified_top = int(np.argmax(modified_scores)) if modified_retained else None
            original_top_token = labels[original_top] if original_top is not None else "none"
            modified_top_token = labels[modified_top] if modified_top is not None else "none"
            original_top_position = positions[original_top] if original_top is not None else ""
            modified_top_position = positions[modified_top] if modified_top is not None else ""
            sentence_results.append({
                "k": k,
                "original_scores": original_scores,
                "modified_scores": modified_scores,
                "original_thresholds": original_thresholds,
                "modified_thresholds": modified_thresholds,
            })
            summary_rows.append({
                "sentence_id": sentence_id,
                "gold_label": gold_label,
                "prediction": prediction,
                "prediction_probability": f"{probability:.8f}",
                "k": f"{k:.1f}",
                "displayed_tokens": len(positions),
                "original_retained": original_retained,
                "modified_retained": modified_retained,
                "original_top_token": original_top_token,
                "original_top_position": original_top_position,
                "modified_top_token": modified_top_token,
                "modified_top_position": modified_top_position,
                "same_top_token": "yes" if original_top_position == modified_top_position else "no",
            })
            original_rel = relative(original_scores)
            modified_rel = relative(modified_scores)
            for local_index, token_position in enumerate(positions):
                token_rows.append({
                    "sentence_id": sentence_id,
                    "k": f"{k:.1f}",
                    "token_position": token_position,
                    "token": tokens[token_position],
                    "original_raw_score": f"{float(original_scores[local_index]):.10f}",
                    "original_relative_score": f"{float(original_rel[local_index]):.10f}",
                    "modified_raw_score": f"{float(modified_scores[local_index]):.10f}",
                    "modified_relative_score": f"{float(modified_rel[local_index]):.10f}",
                })
            for method, masks, means, stds, thresholds, region, stats_cells in (
                ("original_full_matrix", original_masks, original_means, original_stds,
                 original_thresholds, "full_TxT", len(tokens) ** 2),
                ("content_statistics_only", modified_masks, modified_means, modified_stds,
                 modified_thresholds, "content_square", (len(tokens) - 2) ** 2),
            ):
                for head_index in range(12):
                    head_rows.append({
                        "sentence_id": sentence_id,
                        "k": f"{k:.1f}",
                        "method": method,
                        "head": head_index + 1,
                        "stats_region": region,
                        "stats_cells": stats_cells,
                        "mean": f"{float(means[head_index].item()):.10f}",
                        "std": f"{float(stds[head_index].item()):.10f}",
                        "threshold": f"{float(thresholds[head_index].item()):.10f}",
                        "weight": f"{float(original_weights[head_index].item()):.10f}",
                        "kept_entries": int((masks[head_index] > 0).sum().item()),
                        "total_matrix_entries": int(masks.shape[-1] ** 2),
                    })

        save_k_sweep_figure(
            sentence_id=sentence_id, text=text, gold=gold_label,
            prediction=prediction, probability=probability, tokens=tokens,
            positions=positions, labels=labels, results=sentence_results,
            output=figures / f"{sentence_id}_controlled_k_sweep.png",
        )
        print(f"completed {sentence_id} for K={K_VALUES} on CUDA")

    write_csv(output / "summary_by_sentence_and_k.csv", summary_rows)
    write_csv(output / "token_scores_by_k.csv", token_rows)
    write_csv(output / "head_statistics_by_k.csv", head_rows)
    write_report(output / "REPORT.md", summary_rows)
    metadata = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "device": "cuda",
        "sentences": [item[0] for item in sentences],
        "k_values": list(K_VALUES),
        "controlled_variable": "mu/sigma statistics region only",
        "fixed_components": [
            "same 12-layer per-head row-normalized rollout",
            "same >= binary operator",
            "same max rollout head weights",
            "same unnormalized weighted aggregation",
            "same CLS-row read-out",
        ],
        "trdp1_source_sha256": sha256(SOURCE),
        "source_unchanged": True,
        "figures": "one eight-panel original-vs-content-statistics K-sweep figure per sentence",
        "matrix_visualizations": False,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
