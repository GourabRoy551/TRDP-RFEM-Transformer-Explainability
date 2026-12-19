"""Run both RFEM comparisons for all ten TRDP1 sentences and all K values."""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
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
from transformers import BertForSequenceClassification, BertTokenizer


PROJECT = Path(__file__).resolve().parents[1]
PARENT = PROJECT.parent
BASE_RUNNER = PARENT / "src" / "run_simple_comparison.py"
CONTROLLED_RUNNER = (
    PARENT / "controlled_content_statistics_ablation" / "src" / "run_controlled_ablation.py"
)
MODEL_NAME = "textattack/bert-base-uncased-SST-2"
K_VALUES = (0.0, 0.3, 0.5, 1.0)
SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]"}
PUNCTUATION = set(".,!?;:'\"()-")

BLUE = "#4472C4"
GREEN = "#2E8B57"
ORANGE = "#D16B28"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sentence-ids", help="Optional comma-separated subset")
    return parser.parse_args()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    return values / maximum if maximum > 0 else np.zeros_like(values)


def compact(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 0.001 or abs(value) >= 1000:
        return f"{value:.2e}"
    return f"{value:.6f}"


def clean_token(token: str) -> str:
    return token.replace("##", "")


def meghna_parameterized(diag: dict, k: float) -> tuple[torch.Tensor, dict]:
    """Keep Meghna's pipeline fixed and expose K as a sweep parameter."""
    rollout = diag["rollout"]
    means = diag["means"]
    stds = diag["stds"]
    weights = diag["weights"]
    thresholds = means + k * stds
    binary = (rollout > thresholds[:, None, None]).float()
    aggregate = (weights[:, None, None] * binary).sum(dim=0)
    denominator = aggregate.abs().max()
    if float(denominator.item()) > 0:
        aggregate = aggregate / denominator
    aggregate = aggregate.clone()
    aggregate[0, 0] = 0
    updated = dict(diag)
    updated["thresholds"] = thresholds
    updated["binary"] = binary
    return aggregate[0], updated


def add_panel(
    ax: plt.Axes,
    *,
    values: np.ndarray,
    labels: list[str],
    positions: list[int],
    color: str,
    method: str,
    k: float,
    thresholds: torch.Tensor,
) -> None:
    rel = relative(values)
    retained = int((values > 0).sum())
    if retained:
        top_index = int(np.argmax(values))
        top_text = f"{positions[top_index]} '{labels[top_index]}' ({compact(float(values[top_index]))})"
    else:
        top_text = "none"
    y = np.arange(len(labels))
    ax.barh(y, rel, color=color, height=0.66)
    ax.set_xlim(0, 1.40)
    ax.set_yticks(y, [f"{p}: {t}" for p, t in zip(positions, labels)])
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.set_xlabel("Relative score", fontsize=8)
    for index, (native, relative_value) in enumerate(zip(values, rel)):
        ax.text(
            max(float(relative_value) + 0.015, 0.015),
            index,
            f"{compact(float(native))} | {relative_value:.3f}",
            va="center",
            fontsize=6.3,
            color="#28313F",
        )
    threshold_min = float(thresholds.min().item())
    threshold_max = float(thresholds.max().item())
    ax.set_title(
        f"{method} | K={k:.1f} | retained {retained}/{len(labels)} | top {top_text}\n"
        f"12-head threshold range [{compact(threshold_min)}, {compact(threshold_max)}]",
        fontsize=9.0,
        fontweight="bold",
        color=color,
        pad=6,
    )


def save_sweep_figure(
    *,
    output: Path,
    sentence_id: str,
    text: str,
    gold: str,
    prediction: str,
    probability: float,
    tokens: list[str],
    positions: list[int],
    labels: list[str],
    rows: list[dict],
    comparison_title: str,
    left_title: str,
    right_title: str,
    right_color: str,
    footer: str,
) -> None:
    figure, axes = plt.subplots(4, 2, figsize=(25, 23), facecolor="white")
    token_string = "  ".join(f"{index}:{token}" for index, token in enumerate(tokens))
    figure.suptitle(f"{sentence_id} - {comparison_title}", fontsize=20, fontweight="bold", y=0.992)
    figure.text(0.5, 0.970, text, ha="center", fontsize=12.5)
    figure.text(
        0.5,
        0.949,
        f"Gold: {gold} | Prediction: {prediction} ({probability:.8f}) | "
        f"T={len(tokens)} | H=12 | K={{0.0, 0.3, 0.5, 1.0}}",
        ha="center",
        fontsize=9.6,
        color="#374151",
    )
    figure.text(0.5, 0.931, f"Tokenizer positions - {token_string}", ha="center", fontsize=7.8, color="#5B6472")
    figure.text(0.27, 0.905, left_title, ha="center", fontsize=13, fontweight="bold", color=BLUE)
    figure.text(0.755, 0.905, right_title, ha="center", fontsize=13, fontweight="bold", color=right_color)

    for row_index, result in enumerate(rows):
        add_panel(
            axes[row_index, 0], values=result["left_scores"], labels=labels,
            positions=positions, color=BLUE, method="Original TRDP1",
            k=result["k"], thresholds=result["left_diag"]["thresholds"],
        )
        add_panel(
            axes[row_index, 1], values=result["right_scores"], labels=labels,
            positions=positions, color=right_color, method=result["right_method"],
            k=result["k"], thresholds=result["right_diag"]["thresholds"],
        )
    figure.text(0.5, 0.012, footer, ha="center", fontsize=9.0, color="#4B5563")
    figure.subplots_adjust(left=0.06, right=0.985, top=0.875, bottom=0.045, hspace=0.55, wspace=0.15)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def append_rows(
    *,
    comparison: str,
    sentence_id: str,
    k: float,
    labels: list[str],
    positions: list[int],
    left_scores: np.ndarray,
    right_scores: np.ndarray,
    left_diag: dict,
    right_diag: dict,
    summary_rows: list[dict],
    token_rows: list[dict],
    head_rows: list[dict],
    gold: str,
    prediction: str,
    probability: float,
) -> None:
    left_retained = int((left_scores > 0).sum())
    right_retained = int((right_scores > 0).sum())
    left_top = int(np.argmax(left_scores)) if left_retained else None
    right_top = int(np.argmax(right_scores)) if right_retained else None
    same_top = (
        (left_top is None and right_top is None)
        or (left_top is not None and right_top is not None and left_top == right_top)
    )
    summary_rows.append({
        "comparison": comparison,
        "sentence_id": sentence_id,
        "gold_label": gold,
        "prediction": prediction,
        "prediction_probability": f"{probability:.8f}",
        "k": f"{k:.1f}",
        "displayed_tokens": len(labels),
        "left_retained": left_retained,
        "right_retained": right_retained,
        "left_top_token": labels[left_top] if left_top is not None else "none",
        "right_top_token": labels[right_top] if right_top is not None else "none",
        "same_top_token": "yes" if same_top else "no",
    })
    left_rel = relative(left_scores)
    right_rel = relative(right_scores)
    for index, position in enumerate(positions):
        token_rows.append({
            "comparison": comparison,
            "sentence_id": sentence_id,
            "k": f"{k:.1f}",
            "token_position": position,
            "token": labels[index],
            "left_native_score": f"{float(left_scores[index]):.10f}",
            "left_relative_score": f"{float(left_rel[index]):.10f}",
            "right_native_score": f"{float(right_scores[index]):.10f}",
            "right_relative_score": f"{float(right_rel[index]):.10f}",
        })
    for side, diag in (("left", left_diag), ("right", right_diag)):
        total = int(diag["binary"].shape[-1] ** 2)
        for head_index in range(12):
            head_rows.append({
                "comparison": comparison,
                "sentence_id": sentence_id,
                "k": f"{k:.1f}",
                "side": side,
                "head": head_index + 1,
                "stats_cells": int(diag["stats_cells"]),
                "mean": f"{float(diag['means'][head_index].item()):.10f}",
                "std": f"{float(diag['stds'][head_index].item()):.10f}",
                "threshold": f"{float(diag['thresholds'][head_index].item()):.10f}",
                "weight": f"{float(diag['weights'][head_index].item()):.10f}",
                "kept_entries": int((diag["binary"][head_index] > 0).sum().item()),
                "total_entries": total,
            })


def write_report(path: Path, rows: list[dict]) -> None:
    lines = [
        "# Dual RFEM comparison across all K values",
        "",
        "The same ten TRDP1 sentences were evaluated at K = 0.0, 0.3, 0.5 and 1.0.",
        "",
        "1. **Full-pipeline comparison:** original TRDP1 versus Meghna's supplied pipeline. "
        "K=0 is exact-source-equivalent; K>0 parameterizes only the sigma multiplier in her otherwise unchanged pipeline.",
        "2. **Controlled comparison:** original full-matrix statistics versus content-square statistics. "
        "Only the cells defining mean and standard deviation change.",
        "",
    ]
    for comparison in ("full_pipeline", "controlled_statistics"):
        lines.extend([f"## {comparison}", "", "| K | Left average retained | Right average retained | Top changed |", "|---:|---:|---:|---:|"])
        for k in K_VALUES:
            subset = [row for row in rows if row["comparison"] == comparison and float(row["k"]) == k]
            left_average = np.mean([int(row["left_retained"]) for row in subset])
            right_average = np.mean([int(row["right_retained"]) for row in subset])
            changed = sum(row["same_top_token"] == "no" for row in subset)
            lines.append(f"| {k:.1f} | {left_average:.2f} | {right_average:.2f} | {changed}/10 |")
        lines.append("")
    lines.extend([
        "## Interpretation boundary",
        "",
        "The full-pipeline figures compare two implementations with several differences. The controlled figures isolate Meghna's email recommendation. "
        "Retained tokens describe attention-rollout selection, not causal or semantic faithfulness.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to verify Meghna's exact K=0 implementation")
    base = load_module("rfem_base_runner", BASE_RUNNER)
    controlled = load_module("rfem_controlled_runner", CONTROLLED_RUNNER)
    base.verify_sources()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or PROJECT / "outputs" / f"dual_k_sweep_{timestamp}").resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty output directory: {output}")
    full_figures = output / "figures" / "comparison_1_full_pipeline"
    controlled_figures = output / "figures" / "comparison_2_controlled_statistics"
    full_figures.mkdir(parents=True, exist_ok=True)
    controlled_figures.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")

    sentences, ours = base.load_trdp1_contract()
    if args.sentence_ids:
        selected = {value.strip() for value in args.sentence_ids.split(",") if value.strip()}
        sentences = [item for item in sentences if item[0] in selected]
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, output_attentions=True, attn_implementation="eager",
        use_safetensors=False, local_files_only=True,
    ).to(device)
    model.eval()
    MeghnaRFEM = base.load_meghna_class()
    exact_meghna = MeghnaRFEM()
    exact_meghna.model = model

    summary_rows: list[dict] = []
    token_rows: list[dict] = []
    head_rows: list[dict] = []

    for sentence_id, text, gold in sentences:
        encoded = tokenizer(text, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        model_inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            model_output = model(**model_inputs, output_attentions=True, return_dict=True)
        if model_output.attentions is None:
            raise RuntimeError("Model did not return attentions")
        head_rollouts, _ = ours["rfem_per_head_rollout"](model_output.attentions)
        base.expose_attention_getters(model, model_output.attentions)
        meghna_base_diag = base.meghna_diagnostics(model_output.attentions, model_inputs["attention_mask"])

        display = [
            index for index, token in enumerate(tokens)
            if token not in SPECIAL_TOKENS and token not in PUNCTUATION
        ]
        labels = [clean_token(tokens[index]) for index in display]
        prediction_index = int(model_output.logits.argmax(dim=-1).item())
        prediction = "POS" if prediction_index == 1 else "NEG"
        probability = float(torch.softmax(model_output.logits, dim=-1)[0, prediction_index].item())

        full_rows = []
        controlled_rows = []
        for k in K_VALUES:
            with contextlib.redirect_stdout(io.StringIO()):
                original_masks, original_means, original_stds, original_thresholds = ours["rfem_k_sigma_filter"](
                    head_rollouts, k=k
                )
                original_map, original_weights = ours["rfem_aggregate_heads_weighted"](
                    original_masks, head_rollouts
                )
            original_scores = original_map[0].detach().cpu().numpy()[display]
            original_diag = base.tensor_diagnostics(
                head_rollouts, original_means, original_stds, original_thresholds,
                original_masks, original_weights, head_rollouts.shape[-1] ** 2,
            )

            content_masks, content_means, content_stds, content_thresholds = controlled.content_statistics_filter(
                head_rollouts, k=k
            )
            with contextlib.redirect_stdout(io.StringIO()):
                content_map, content_weights = ours["rfem_aggregate_heads_weighted"](
                    content_masks, head_rollouts
                )
            if not torch.equal(original_weights, content_weights):
                raise RuntimeError("Controlled head weights changed")
            content_scores = content_map[0].detach().cpu().numpy()[display]
            content_diag = base.tensor_diagnostics(
                head_rollouts, content_means, content_stds, content_thresholds,
                content_masks, content_weights, (len(tokens) - 2) ** 2,
            )

            meghna_row, meghna_diag = meghna_parameterized(meghna_base_diag, k)
            meghna_scores = meghna_row.detach().cpu().numpy()[display]
            if k == 0.0:
                with torch.no_grad():
                    exact_scores = exact_meghna.generate_rfem(
                        model_inputs["input_ids"], model_inputs["attention_mask"]
                    ).squeeze(0)
                if not torch.equal(meghna_diag["binary"], exact_meghna.binary_map[0]):
                    raise RuntimeError(f"K=0 Meghna mask mismatch for {sentence_id}")
                if not torch.allclose(meghna_row, exact_scores, atol=1e-7, rtol=1e-6):
                    raise RuntimeError(f"K=0 Meghna score mismatch for {sentence_id}")

            full_rows.append({
                "k": k, "left_scores": original_scores, "right_scores": meghna_scores,
                "left_diag": original_diag, "right_diag": meghna_diag,
                "right_method": "Meghna pipeline (K-extended)",
            })
            controlled_rows.append({
                "k": k, "left_scores": original_scores, "right_scores": content_scores,
                "left_diag": original_diag, "right_diag": content_diag,
                "right_method": "Content statistics only",
            })
            append_rows(
                comparison="full_pipeline", sentence_id=sentence_id, k=k,
                labels=labels, positions=display, left_scores=original_scores,
                right_scores=meghna_scores, left_diag=original_diag,
                right_diag=meghna_diag, summary_rows=summary_rows,
                token_rows=token_rows, head_rows=head_rows, gold=gold,
                prediction=prediction, probability=probability,
            )
            append_rows(
                comparison="controlled_statistics", sentence_id=sentence_id, k=k,
                labels=labels, positions=display, left_scores=original_scores,
                right_scores=content_scores, left_diag=original_diag,
                right_diag=content_diag, summary_rows=summary_rows,
                token_rows=token_rows, head_rows=head_rows, gold=gold,
                prediction=prediction, probability=probability,
            )

        save_sweep_figure(
            output=full_figures / f"{sentence_id}_full_pipeline_k_sweep.png",
            sentence_id=sentence_id, text=text, gold=gold, prediction=prediction,
            probability=probability, tokens=tokens, positions=display, labels=labels,
            rows=full_rows, comparison_title="full-pipeline comparison across K",
            left_title="ORIGINAL TRDP1 PIPELINE",
            right_title="MEGHNA SUPPLIED PIPELINE (K parameter exposed)",
            right_color=GREEN,
            footer="K=0 exactly matches Meghna's supplied function; K>0 changes only its sigma multiplier. Other pipeline differences remain.",
        )
        save_sweep_figure(
            output=controlled_figures / f"{sentence_id}_controlled_statistics_k_sweep.png",
            sentence_id=sentence_id, text=text, gold=gold, prediction=prediction,
            probability=probability, tokens=tokens, positions=display, labels=labels,
            rows=controlled_rows, comparison_title="controlled statistics comparison across K",
            left_title="ORIGINAL TRDP1: FULL T x T STATISTICS",
            right_title="SAME PIPELINE: CONTENT-SQUARE STATISTICS",
            right_color=ORANGE,
            footer="Layers, row normalization, rollout, >= operator, head weights, aggregation and [CLS] read-out are identical; only the statistics cells change.",
        )
        print(f"completed {sentence_id}")

    write_csv(output / "summary_by_comparison_sentence_and_k.csv", summary_rows)
    write_csv(output / "token_scores_by_comparison_and_k.csv", token_rows)
    write_csv(output / "head_statistics_by_comparison_and_k.csv", head_rows)
    write_report(output / "REPORT.md", summary_rows)
    metadata = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "device": "cuda",
        "sentences": [item[0] for item in sentences],
        "k_values": list(K_VALUES),
        "comparison_1": "original TRDP1 versus Meghna full supplied pipeline",
        "comparison_1_k_note": "K=0 exact; K>0 parameterized sigma multiplier extension",
        "comparison_2": "controlled full-matrix versus content-square statistics",
        "meghna_k0_verified_against_exact_source": True,
        "existing_outputs_modified": False,
        "figure_count": len(sentences) * 2,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
