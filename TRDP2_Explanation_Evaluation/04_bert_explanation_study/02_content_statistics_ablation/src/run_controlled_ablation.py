"""Controlled RFEM ablation: change only the threshold-statistics region."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import BertForSequenceClassification, BertTokenizer


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "references" / "trdp1" / "rfem_pipeline.py"
SOURCE_SHA256 = "f10ea65db90c9672eb2e53de9a6ed0a535150362912818013801c1e049293356"
MODEL_NAME = "textattack/bert-base-uncased-SST-2"
SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]"}
PUNCTUATION = set(".,!?;:'\"()-")
ORIGINAL_COLOR = "#4472C4"
MODIFIED_COLOR = "#C86B2A"
ORIGINAL_LIGHT = "#EAF1FB"
MODIFIED_LIGHT = "#FCEFE6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sentence-ids", help="Optional comma-separated subset, e.g. S1,S2")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_trdp1_contract() -> tuple[list[tuple[str, str, str]], dict[str, object]]:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("The copied TRDP1 source hash does not match the preserved original")
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SOURCE))
    sentences = None
    wanted = {
        "rfem_per_head_rollout",
        "rfem_k_sigma_filter",
        "rfem_aggregate_heads_weighted",
    }
    segments: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "sentences" for target in node.targets
        ):
            sentences = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            segment = ast.get_source_segment(source, node)
            if segment is None:
                raise RuntimeError(f"Could not extract {node.name}")
            segments.append(segment)
    found = {segment.split("(", 1)[0].split()[-1] for segment in segments}
    if sentences is None or found != wanted:
        raise RuntimeError("Expected TRDP1 sentences/functions were not found")
    namespace: dict[str, object] = {"torch": torch}
    exec(compile("\n\n".join(segments), str(SOURCE), "exec"), namespace)
    return sentences, namespace


def content_statistics_filter(head_rollouts: torch.Tensor, k: float = 0.0):
    """TRDP1 binary filter with only mu/sigma changed to the content square."""
    heads, tokens, _ = head_rollouts.shape
    content = slice(1, tokens - 1)
    masks = []
    means = []
    stds = []
    thresholds = []
    for head_index in range(heads):
        rollout = head_rollouts[head_index]
        stats_values = rollout[content, content]
        mean = stats_values.mean()
        std = stats_values.std(unbiased=False)
        threshold = mean + k * std
        mask = torch.where(
            rollout >= threshold,
            torch.ones_like(rollout),
            torch.zeros_like(rollout),
        )
        masks.append(mask)
        means.append(mean)
        stds.append(std)
        thresholds.append(threshold)
    return (
        torch.stack(masks),
        torch.stack(means),
        torch.stack(stds),
        torch.stack(thresholds),
    )


def relative(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    return values / maximum if maximum > 0 else np.zeros_like(values)


def clean_token(token: str) -> str:
    return token[2:] if token.startswith("##") else token


def compact(value: float) -> str:
    magnitude = abs(value)
    if magnitude and (magnitude < 1e-4 or magnitude >= 1e4):
        return f"{value:.3e}"
    return f"{value:.6f}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(rollouts, masks, means, stds, thresholds, weights, stats_cells) -> dict:
    return {
        "rollouts": rollouts,
        "masks": masks,
        "means": means,
        "stds": stds,
        "thresholds": thresholds,
        "weights": weights,
        "stats_cells": stats_cells,
    }


def add_table(ax, values: dict, color: str, light: str) -> None:
    ax.axis("off")
    total_cells = int(values["masks"].shape[-1] ** 2)
    rows = []
    for head_index in range(values["masks"].shape[0]):
        kept = int((values["masks"][head_index] > 0).sum().item())
        rows.append([
            f"H{head_index + 1}",
            compact(float(values["means"][head_index].item())),
            compact(float(values["stds"][head_index].item())),
            compact(float(values["thresholds"][head_index].item())),
            compact(float(values["weights"][head_index].item())),
            f"{kept}/{total_cells}",
        ])
    table = ax.table(
        cellText=rows,
        colLabels=["Head", "μₕ", "σₕ", "τₕ", "wₕ", "kept / T²"],
        cellLoc="center",
        colLoc="center",
        colWidths=[0.09, 0.18, 0.18, 0.18, 0.18, 0.19],
        bbox=[0, 0, 1, 0.94],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#C9CED6")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor(color)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif row % 2 == 0:
            cell.set_facecolor(light)
    ax.set_title("Actual per-head values", fontsize=10.5, fontweight="bold", pad=2)


def add_panel(
    spec,
    *,
    title: str,
    color: str,
    light: str,
    raw_scores: np.ndarray,
    labels: list[str],
    positions: list[int],
    values: dict,
    stats_description: str,
) -> None:
    sub = spec.subgridspec(3, 1, height_ratios=[0.14, 0.47, 0.39], hspace=0.22)
    info_ax = plt.gcf().add_subplot(sub[0])
    bars_ax = plt.gcf().add_subplot(sub[1])
    table_ax = plt.gcf().add_subplot(sub[2])

    rel_scores = relative(raw_scores)
    top_index = int(np.argmax(raw_scores))
    retained = int((raw_scores > 0).sum())
    info_ax.axis("off")
    info_ax.add_patch(FancyBboxPatch(
        (0.005, 0.05), 0.99, 0.90,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=light, edgecolor=color, linewidth=1.6,
        transform=info_ax.transAxes,
    ))
    info_ax.text(
        0.025, 0.53,
        f"{title}\n"
        f"Top token: position {positions[top_index]} '{labels[top_index]}' | "
        f"native score = {compact(float(raw_scores[top_index]))} | retained = {retained}/{len(labels)}\n"
        f"12 layers | 12 heads | row-normalized after +I | {stats_description} | "
        "τₕ = μₕ + 0·σₕ | keep ≥ τₕ | same head weighting",
        transform=info_ax.transAxes, ha="left", va="center",
        fontsize=9.9, fontweight="bold", color="#172033", linespacing=1.38,
    )

    y = np.arange(len(labels))
    bars_ax.barh(y, rel_scores, color=color, height=0.68)
    bars_ax.set_xlim(0, 1.43)
    bars_ax.set_yticks(y, [f"{position}: {label}" for position, label in zip(positions, labels)])
    bars_ax.invert_yaxis()
    bars_ax.set_xlabel("Relative score (native score ÷ method maximum)", fontsize=10)
    bars_ax.grid(axis="x", linestyle="--", alpha=0.30)
    bars_ax.set_axisbelow(True)
    bars_ax.spines[["top", "right"]].set_visible(False)
    bars_ax.tick_params(axis="y", labelsize=9.2)
    for row_index, (native, rel) in enumerate(zip(raw_scores, rel_scores)):
        bars_ax.text(max(float(rel) + 0.018, 0.02), row_index,
                     f"native={compact(float(native))}   rel={rel:.3f}",
                     va="center", ha="left", fontsize=8.1, color="#202633")
    add_table(table_ax, values, color, light)


def save_comparison_figure(
    *, sentence_id: str, text: str, gold: str, prediction: str, probability: float,
    all_tokens: list[str], positions: list[int], labels: list[str],
    original_scores: np.ndarray, modified_scores: np.ndarray,
    original_values: dict, modified_values: dict, output: Path,
) -> None:
    height = max(15.5, 0.31 * len(labels) + 11.3)
    fig = plt.figure(figsize=(24, height), facecolor="white")
    outer = fig.add_gridspec(2, 2, height_ratios=[0.09, 0.91], hspace=0.05, wspace=0.12)
    header = fig.add_subplot(outer[0, :])
    header.axis("off")
    token_string = "  ".join(f"{index}:{token}" for index, token in enumerate(all_tokens))
    header.text(0.5, 0.86, f"{sentence_id} — controlled content-statistics ablation",
                ha="center", va="center", fontsize=18, fontweight="bold", color="#15233B")
    header.text(0.5, 0.58, text, ha="center", va="center", fontsize=12.5, color="#222222")
    header.text(0.5, 0.32,
                f"Gold: {gold}  |  Prediction: {prediction}  |  probability: {probability:.8f}  |  "
                f"T = {len(all_tokens)} tokens  |  H = 12 heads  |  K = 0  |  only μₕ/σₕ region changes",
                ha="center", va="center", fontsize=10.8, color="#333333")
    header.text(0.5, 0.08, f"Tokenizer positions — {token_string}",
                ha="center", va="center", fontsize=8.7, color="#4B5563")

    add_panel(
        outer[1, 0], title="Original TRDP1 RFEM", color=ORIGINAL_COLOR,
        light=ORIGINAL_LIGHT, raw_scores=original_scores, labels=labels,
        positions=positions, values=original_values,
        stats_description=f"stats: full T×T = {len(all_tokens) ** 2} cells/head",
    )
    add_panel(
        outer[1, 1], title="TRDP1 + Meghna's statistics suggestion", color=MODIFIED_COLOR,
        light=MODIFIED_LIGHT, raw_scores=modified_scores, labels=labels,
        positions=positions, values=modified_values,
        stats_description=f"stats: content square = {(len(all_tokens) - 2) ** 2} cells/head",
    )
    fig.text(0.5, 0.012,
             "Controlled comparison: rollout, layers, normalization, ≥ rule, weights and aggregation are identical; only the cells used for μₕ and σₕ change.",
             ha="center", va="bottom", fontsize=9.2, color="#4B5563")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(path: Path, rows: list[dict]) -> None:
    changed_top = sum(row["same_top_token"] == "no" for row in rows)
    original_average = float(np.mean([int(row["original_retained"]) for row in rows]))
    modified_average = float(np.mean([int(row["modified_retained"]) for row in rows]))
    lines = [
        "# Controlled RFEM content-statistics ablation",
        "",
        "## Question",
        "",
        "What changes when `[CLS]` and `[SEP]` are excluded from the mean and standard-deviation calculation, while every other part of our TRDP1 implementation stays fixed?",
        "",
        "## Controlled change",
        "",
        "Original statistics use every entry of the T × T per-head rollout matrix:",
        "",
        "μₕ = (1/T²) Σᵢⱼ Âₕ(i,j)",
        "",
        "Modified statistics use only content-token rows and columns C = {1,…,T−2}:",
        "",
        "μₕᶜ = (1/|C|²) Σᵢ∈C Σⱼ∈C Âₕ(i,j)",
        "",
        "Both sides use K = 0, therefore τₕ = μₕ. All 12 layers, row normalization, rollout order, binary ≥ operator, head weights, aggregation and `[CLS]`-row read-out are identical.",
        "",
        "## Results",
        "",
        f"- Original average retained displayed tokens: **{original_average:.2f}**.",
        f"- Content-statistics average retained displayed tokens: **{modified_average:.2f}**.",
        f"- Top token changed in **{changed_top}/{len(rows)}** sentences.",
        "",
        "| Sentence | Gold | Original retained | Modified retained | Original top | Modified top | Same top? |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sentence_id']} | {row['gold_label']} | {row['original_retained']}/{row['displayed_tokens']} | "
            f"{row['modified_retained']}/{row['displayed_tokens']} | `{row['original_top_token']}` | "
            f"`{row['modified_top_token']}` | {row['same_top_token']} |"
        )
    lines.extend([
        "",
        "## Interpretation rule",
        "",
        "Unlike the earlier complete-code comparison, every observed difference in this experiment is attributable to the statistics region used for μₕ and σₕ. This experiment does not claim that attention is automatically a faithful explanation; it tests only the effect of Meghna's threshold-calibration suggestion inside our implementation.",
        "",
        "The copied TRDP1 source is unchanged and verified by SHA-256. The modified filter exists only in the separate experiment runner.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or ROOT / "outputs" / f"controlled_ablation_{timestamp}").resolve()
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
        original_masks, original_means, original_stds, original_thresholds = functions["rfem_k_sigma_filter"](
            rollouts, k=0.0
        )
        modified_masks, modified_means, modified_stds, modified_thresholds = content_statistics_filter(
            rollouts, k=0.0
        )
        original_map, original_weights = functions["rfem_aggregate_heads_weighted"](
            original_masks, rollouts
        )
        modified_map, modified_weights = functions["rfem_aggregate_heads_weighted"](
            modified_masks, rollouts
        )
        if not torch.equal(original_weights, modified_weights):
            raise RuntimeError(f"Head weights changed unexpectedly for {sentence_id}")

        display_positions = [
            index for index, token in enumerate(tokens)
            if token not in SPECIAL_TOKENS and token not in PUNCTUATION
        ]
        display_labels = [clean_token(tokens[index]) for index in display_positions]
        original_scores = original_map[0, display_positions].detach().cpu().numpy()
        modified_scores = modified_map[0, display_positions].detach().cpu().numpy()
        original_top = int(np.argmax(original_scores))
        modified_top = int(np.argmax(modified_scores))
        prediction_index = int(model_output.logits.argmax(dim=-1).item())
        prediction = "POS" if prediction_index == 1 else "NEG"
        probability = float(torch.softmax(model_output.logits, dim=-1)[0, prediction_index].item())

        original_values = diagnostics(
            rollouts, original_masks, original_means, original_stds,
            original_thresholds, original_weights, len(tokens) ** 2,
        )
        modified_values = diagnostics(
            rollouts, modified_masks, modified_means, modified_stds,
            modified_thresholds, modified_weights, (len(tokens) - 2) ** 2,
        )
        save_comparison_figure(
            sentence_id=sentence_id, text=text, gold=gold_label,
            prediction=prediction, probability=probability, all_tokens=tokens,
            positions=display_positions, labels=display_labels,
            original_scores=original_scores, modified_scores=modified_scores,
            original_values=original_values, modified_values=modified_values,
            output=figures / f"{sentence_id}_original_vs_content_stats.png",
        )

        summary_rows.append({
            "sentence_id": sentence_id,
            "gold_label": gold_label,
            "prediction": prediction,
            "prediction_probability": f"{probability:.8f}",
            "total_model_tokens": len(tokens),
            "displayed_tokens": len(display_positions),
            "original_retained": int((original_scores > 0).sum()),
            "modified_retained": int((modified_scores > 0).sum()),
            "original_top_token": display_labels[original_top],
            "original_top_raw_score": f"{float(original_scores[original_top]):.10f}",
            "modified_top_token": display_labels[modified_top],
            "modified_top_raw_score": f"{float(modified_scores[modified_top]):.10f}",
            "same_top_token": "yes" if original_top == modified_top else "no",
        })
        original_rel = relative(original_scores)
        modified_rel = relative(modified_scores)
        for local_index, token_position in enumerate(display_positions):
            token_rows.append({
                "sentence_id": sentence_id,
                "token_position": token_position,
                "token": tokens[token_position],
                "original_raw_score": f"{float(original_scores[local_index]):.10f}",
                "original_relative_score": f"{float(original_rel[local_index]):.10f}",
                "modified_raw_score": f"{float(modified_scores[local_index]):.10f}",
                "modified_relative_score": f"{float(modified_rel[local_index]):.10f}",
            })
        for method, values, region in (
            ("original_full_matrix", original_values, "full_TxT"),
            ("content_statistics_only", modified_values, "content_square"),
        ):
            total_entries = int(values["masks"].shape[-1] ** 2)
            for head_index in range(12):
                head_rows.append({
                    "sentence_id": sentence_id,
                    "method": method,
                    "head": head_index + 1,
                    "stats_region": region,
                    "stats_cells": values["stats_cells"],
                    "k": "0.0",
                    "mean": f"{float(values['means'][head_index].item()):.10f}",
                    "std": f"{float(values['stds'][head_index].item()):.10f}",
                    "threshold": f"{float(values['thresholds'][head_index].item()):.10f}",
                    "weight": f"{float(values['weights'][head_index].item()):.10f}",
                    "kept_entries": int((values["masks"][head_index] > 0).sum().item()),
                    "total_matrix_entries": total_entries,
                })
        print(f"completed {sentence_id} on CUDA")

    write_csv(output / "summary.csv", summary_rows)
    write_csv(output / "token_scores.csv", token_rows)
    write_csv(output / "head_statistics.csv", head_rows)
    write_report(output / "REPORT.md", summary_rows)
    metadata = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "device": "cuda",
        "sentences": [row["sentence_id"] for row in summary_rows],
        "k": 0.0,
        "controlled_variable": "mu/sigma statistics region only: full T x T versus content square",
        "fixed_components": [
            "same 12-layer per-head row-normalized rollout",
            "same >= binary operator",
            "same max rollout head weights",
            "same unnormalized weighted aggregation",
            "same CLS-row read-out",
        ],
        "trdp1_source_sha256": sha256(SOURCE),
        "source_unchanged": True,
        "matrix_visualizations": False,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
