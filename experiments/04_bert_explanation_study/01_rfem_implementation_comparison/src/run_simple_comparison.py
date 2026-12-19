"""Run an exact-source TRDP1 RFEM versus Meghna RFEM comparison."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import BertForSequenceClassification, BertTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUR_SOURCE = ROOT / "references" / "trdp1" / "rfem_pipeline.py"
MEGHNA_SOURCE = ROOT / "references" / "meghna" / "rfem_bert_functions.py"
MODEL_NAME = "textattack/bert-base-uncased-SST-2"
OUR_SHA256 = "f10ea65db90c9672eb2e53de9a6ed0a535150362912818013801c1e049293356"
MEGHNA_SHA256 = "cd134edb1cdbff8894be4e992f4fbdb1368a5c223e6c368af09aaaba5efbe358"
SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]"}
PUNCTUATION = set(".,!?;:'\"()-")
OURS_COLOR = "#4472C4"
MEGHNA_COLOR = "#2E8B57"
OURS_LIGHT = "#EAF1FB"
MEGHNA_LIGHT = "#E9F5EE"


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


def verify_sources() -> None:
    for path, expected in ((OUR_SOURCE, OUR_SHA256), (MEGHNA_SOURCE, MEGHNA_SHA256)):
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"Preserved source changed: {path} ({actual} != {expected})")


def load_trdp1_contract() -> tuple[list[tuple[str, str, str]], dict[str, object]]:
    """Extract the original sentences and exact functions without running the source main."""
    source = OUR_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(OUR_SOURCE))
    sentences = None
    wanted = {
        "rfem_per_head_rollout",
        "rfem_k_sigma_filter",
        "rfem_aggregate_heads_weighted",
        "rfem_extract_token_relevance",
    }
    function_segments: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "sentences" for target in node.targets
        ):
            sentences = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            segment = ast.get_source_segment(source, node)
            if segment is None:
                raise RuntimeError(f"Could not extract {node.name} from TRDP1 source")
            function_segments.append(segment)
    found = {segment.split("(", 1)[0].split()[-1] for segment in function_segments}
    if sentences is None or found != wanted:
        raise RuntimeError("The expected TRDP1 sentence/function contract was not found")
    namespace: dict[str, object] = {
        "torch": torch,
        "SPECIAL_TOKENS": ("[CLS]", "[SEP]", "[PAD]"),
        "PUNCT_SET": PUNCTUATION,
    }
    exec(compile("\n\n".join(function_segments), str(OUR_SOURCE), "exec"), namespace)
    return sentences, namespace


def load_meghna_class() -> type:
    """Load the unchanged attachment, normalizing only mixed top-level indentation."""
    source = MEGHNA_SOURCE.read_text(encoding="utf-8")
    namespace: dict[str, object] = {"torch": torch}
    starts = [match.start() for match in re.finditer(r"(?m)^[ \t]*def ", source)]
    if len(starts) != 4:
        raise RuntimeError("Expected four functions in Meghna's attachment")
    segments = [source[start:end] for start, end in zip(starts, starts[1:] + [len(source)])]
    executable_source = "\n\n".join(textwrap.dedent(segment).strip() for segment in segments)
    exec(compile(executable_source, str(MEGHNA_SOURCE), "exec"), namespace)
    methods = {
        name: namespace[name]
        for name in ("generate_rfem", "get_fem", "weighted_feature_map", "get_binary_map")
    }
    return type("MeghnaRFEM", (), methods)


def expose_attention_getters(
    model: BertForSequenceClassification, attentions: tuple[torch.Tensor, ...]
) -> None:
    """Provide the get_attn() interface expected by Meghna's original pipeline."""
    layers = model.bert.encoder.layer
    if len(layers) != len(attentions):
        raise RuntimeError("Model layer count and returned attention count differ")
    for layer, attention in zip(layers, attentions):
        layer.attention.self.get_attn = lambda attention=attention: attention


def meghna_diagnostics(
    attentions: tuple[torch.Tensor, ...], attention_mask: torch.Tensor
) -> dict[str, torch.Tensor | int]:
    """Recompute Meghna's exact intermediates for reporting, not for method output."""
    joint = None
    for layer_index in range(1, len(attentions)):
        attention = attentions[layer_index].detach()
        residual = torch.eye(
            attention.size(-1), device=attention.device, dtype=attention.dtype
        ).unsqueeze(0)
        augmented = attention + residual
        joint = augmented if joint is None else torch.matmul(joint, augmented)
    if joint is None:
        raise RuntimeError("Meghna rollout requires at least two attention layers")

    batch_size, heads, height, width = joint.shape
    content_mask = torch.zeros(
        (batch_size, height, width), dtype=torch.bool, device=joint.device
    )
    for batch_index in range(batch_size):
        sequence_length = int(attention_mask[batch_index].sum().item())
        if sequence_length > 2:
            content_mask[batch_index, 1 : sequence_length - 1, 1 : sequence_length - 1] = True
        else:
            content_mask[batch_index, :, :] = True
    expanded = content_mask.unsqueeze(1).expand(-1, heads, -1, -1)
    valid_count = expanded.sum(dim=(2, 3), keepdim=True).clamp(min=1)
    masked = joint.masked_fill(~expanded, 0.0)
    means = masked.sum(dim=(2, 3), keepdim=True) / valid_count
    variance_map = ((joint - means) ** 2).masked_fill(~expanded, 0.0)
    variances = variance_map.sum(dim=(2, 3), keepdim=True) / valid_count
    stds = torch.sqrt(variances + 1e-8)
    thresholds = means
    binary = (joint > thresholds).float()
    weights = torch.amax(joint, dim=(2, 3))
    return {
        "rollout": joint[0],
        "means": means[0, :, 0, 0],
        "stds": stds[0, :, 0, 0],
        "thresholds": thresholds[0, :, 0, 0],
        "binary": binary[0],
        "weights": weights[0],
        "stats_cells": int(valid_count[0, 0, 0, 0].item()),
    }


def relative(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    return values / maximum if maximum > 0 else np.zeros_like(values)


def clean_token(token: str) -> str:
    return token[2:] if token.startswith("##") else token


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compact_number(value: float) -> str:
    absolute = abs(value)
    if absolute and (absolute < 1e-4 or absolute >= 1e4):
        return f"{value:.3e}"
    return f"{value:.6f}"


def add_head_table(ax: plt.Axes, diagnostics: dict, color: str, light: str) -> None:
    ax.axis("off")
    rows = []
    total_cells = int(diagnostics["binary"].shape[-1] ** 2)
    for head_index in range(int(diagnostics["means"].numel())):
        kept = int((diagnostics["binary"][head_index] > 0).sum().item())
        rows.append([
            f"H{head_index + 1}",
            compact_number(float(diagnostics["means"][head_index].item())),
            compact_number(float(diagnostics["stds"][head_index].item())),
            compact_number(float(diagnostics["thresholds"][head_index].item())),
            compact_number(float(diagnostics["weights"][head_index].item())),
            f"{kept}/{total_cells}",
        ])
    table = ax.table(
        cellText=rows,
        colLabels=["Head", "μₕ", "σₕ", "τₕ", "wₕ", "kept / T²"],
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=[0.09, 0.18, 0.18, 0.18, 0.18, 0.19],
        bbox=[0.0, 0.0, 1.0, 0.94],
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
    ax.set_title("Actual per-head values used in this sentence", fontsize=10.5, fontweight="bold", pad=2)


def add_method_panel(
    spec,
    *,
    title: str,
    color: str,
    light: str,
    labels: list[str],
    positions: list[int],
    raw_scores: np.ndarray,
    diagnostics: dict,
    settings_lines: list[str],
) -> None:
    sub = spec.subgridspec(3, 1, height_ratios=[0.14, 0.47, 0.39], hspace=0.22)
    meta_ax = plt.gcf().add_subplot(sub[0])
    bar_ax = plt.gcf().add_subplot(sub[1])
    table_ax = plt.gcf().add_subplot(sub[2])

    relative_scores = relative(raw_scores)
    retained = int((raw_scores > 0).sum())
    top_local = int(np.argmax(raw_scores))
    meta_ax.axis("off")
    meta_ax.add_patch(FancyBboxPatch(
        (0.005, 0.05), 0.99, 0.90,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        transform=meta_ax.transAxes,
        facecolor=light,
        edgecolor=color,
        linewidth=1.6,
    ))
    summary = (
        f"{title}\n"
        f"Top token: position {positions[top_local]} '{labels[top_local]}' | "
        f"native score = {compact_number(float(raw_scores[top_local]))} | "
        f"retained = {retained}/{len(labels)} displayed content tokens\n"
        + " | ".join(settings_lines)
    )
    meta_ax.text(0.025, 0.53, summary, transform=meta_ax.transAxes, va="center", ha="left",
                 fontsize=10.1, color="#172033", linespacing=1.38, fontweight="bold")

    y = np.arange(len(labels))
    bar_ax.barh(y, relative_scores, color=color, height=0.68)
    bar_ax.set_xlim(0, 1.43)
    bar_ax.set_xlabel("Relative score (native score ÷ method maximum)", fontsize=10)
    bar_ax.set_yticks(y, [f"{position}: {label}" for position, label in zip(positions, labels)])
    bar_ax.invert_yaxis()
    bar_ax.grid(axis="x", linestyle="--", alpha=0.30)
    bar_ax.set_axisbelow(True)
    bar_ax.tick_params(axis="y", labelsize=9.2)
    bar_ax.tick_params(axis="x", labelsize=9)
    bar_ax.spines[["top", "right"]].set_visible(False)
    for local_index, (native, rel) in enumerate(zip(raw_scores, relative_scores)):
        label = f"native={compact_number(float(native))}   rel={rel:.3f}"
        bar_ax.text(max(float(rel) + 0.018, 0.02), local_index, label,
                    va="center", ha="left", fontsize=8.1, color="#202633")
    add_head_table(table_ax, diagnostics, color, light)


def save_side_by_side(
    *,
    sentence_id: str,
    text: str,
    gold_label: str,
    prediction: str,
    probability: float,
    all_tokens: list[str],
    display_positions: list[int],
    display_labels: list[str],
    ours: np.ndarray,
    meghna: np.ndarray,
    ours_diagnostics: dict,
    meghna_diagnostics_values: dict,
    output: Path,
) -> None:
    height = max(15.5, 0.31 * len(display_labels) + 11.3)
    fig = plt.figure(figsize=(24, height), facecolor="white")
    outer = fig.add_gridspec(2, 2, height_ratios=[0.09, 0.91], hspace=0.05, wspace=0.12)
    header = fig.add_subplot(outer[0, :])
    header.axis("off")
    token_string = "  ".join(f"{index}:{token}" for index, token in enumerate(all_tokens))
    header.text(0.5, 0.86, f"{sentence_id} — exact-source RFEM comparison", ha="center", va="center",
                fontsize=18, fontweight="bold", color="#15233B")
    header.text(0.5, 0.58, text, ha="center", va="center", fontsize=12.5, color="#222222")
    header.text(0.5, 0.32,
                f"Gold: {gold_label}  |  Prediction: {prediction}  |  probability: {probability:.8f}  |  "
                f"T = {len(all_tokens)} tokens  |  H = 12 heads  |  shared K = 0",
                ha="center", va="center", fontsize=10.8, color="#333333")
    header.text(0.5, 0.08, f"Tokenizer positions — {token_string}", ha="center", va="center",
                fontsize=8.7, color="#4B5563")

    total_cells = len(all_tokens) ** 2
    content_cells = int(meghna_diagnostics_values["stats_cells"])
    add_method_panel(
        outer[1, 0], title="Our original TRDP1 RFEM", color=OURS_COLOR, light=OURS_LIGHT,
        labels=display_labels, positions=display_positions, raw_scores=ours,
        diagnostics=ours_diagnostics,
        settings_lines=[
            "layers 1–12", "12 heads", "row-normalized after +I",
            f"stats: full T×T = {total_cells} cells/head", "τₕ = μₕ + 0·σₕ", "keep ≥ τₕ",
        ],
    )
    add_method_panel(
        outer[1, 1], title="Meghna's supplied RFEM", color=MEGHNA_COLOR, light=MEGHNA_LIGHT,
        labels=display_labels, positions=display_positions, raw_scores=meghna,
        diagnostics=meghna_diagnostics_values,
        settings_lines=[
            "encoder layers 2–12 (code indices 1–11)", "12 heads", "no row normalization",
            f"stats: content square = {content_cells} cells/head", "τₕ = μₕ + 0·σₕ", "keep > τₕ",
        ],
    )
    fig.text(0.5, 0.012,
             "Bars show final [CLS]-row token scores. 'Native' is the exact method output; 'rel' is used only to make the two panels visually comparable.",
             ha="center", va="bottom", fontsize=9.2, color="#4B5563")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_box(ax, x, y, width, height, text_value, *, face, edge, fontsize=11.0, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=face, edgecolor=edge, linewidth=1.8, transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text_value, ha="center", va="center",
            transform=ax.transAxes, fontsize=fontsize, color="#172033",
            fontweight=weight, linespacing=1.35)
    return patch


def chart_arrow(ax, start, end, color="#566273"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                linewidth=1.6, color=color, transform=ax.transAxes))


def save_implementation_chart(output: Path) -> None:
    """One landscape chart using the TRDP1 report's symbols and arrow flow."""
    fig, ax = plt.subplots(figsize=(24, 14), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.965, "BERT RFEM: our TRDP1 implementation versus Meghna's supplied implementation",
            ha="center", va="center", fontsize=22, fontweight="bold", color="#15233B")
    ax.text(0.5, 0.93,
            "Exact execution path used for all ten sentences — same model, tokens, attention tensors, H = 12 heads, and K = 0",
            ha="center", va="center", fontsize=11.5, color="#4B5563")

    chart_box(ax, 0.31, 0.84, 0.38, 0.065,
              r"Input tokens  $x=([CLS],x_1,\ldots,x_N,[SEP])$", face="#F3F5F8", edge="#697386", fontsize=13, weight="bold")
    chart_box(ax, 0.27, 0.735, 0.46, 0.075,
              r"BERT forward pass  $\longrightarrow$  $A_h^{(l)}\in\mathbb{R}^{T\times T}$" + "\n" +
              r"$L=12$ layers, $H=12$ attention heads, $T=N+2$ tokens",
              face="#F3F5F8", edge="#697386", fontsize=12.5)
    chart_arrow(ax, (0.50, 0.84), (0.50, 0.81))
    ax.text(0.5, 0.695, "same attention tensors split into two exact code paths", ha="center",
            fontsize=10.5, color="#4B5563", fontstyle="italic")
    chart_arrow(ax, (0.50, 0.735), (0.255, 0.655), color=OURS_COLOR)
    chart_arrow(ax, (0.50, 0.735), (0.745, 0.655), color=MEGHNA_COLOR)
    ax.text(0.255, 0.675, "OUR TRDP1 CODE", ha="center", va="center", fontsize=16,
            fontweight="bold", color=OURS_COLOR)
    ax.text(0.745, 0.675, "MEGHNA'S SUPPLIED CODE", ha="center", va="center", fontsize=16,
            fontweight="bold", color=MEGHNA_COLOR)

    chart_box(ax, 0.035, 0.535, 0.44, 0.115,
              r"1. Residual + row normalization, every layer" + "\n" +
              r"$N_h^{(l)}=\dfrac{A_h^{(l)}+I}{\mathrm{row\_sum}(A_h^{(l)}+I)}$" + "\n" +
              r"$\hat A_h=N_h^{(12)}N_h^{(11)}\cdots N_h^{(1)}$",
              face=OURS_LIGHT, edge=OURS_COLOR, fontsize=11.7)
    chart_box(ax, 0.525, 0.535, 0.44, 0.115,
              r"1. Residual only, starts at Python index 1" + "\n" +
              r"$J_h=(A_h^{(2)}+I)(A_h^{(3)}+I)\cdots(A_h^{(12)}+I)$" + "\n" +
              r"11 layers; no row normalization",
              face=MEGHNA_LIGHT, edge=MEGHNA_COLOR, fontsize=11.7)
    chart_arrow(ax, (0.255, 0.535), (0.255, 0.505), color=OURS_COLOR)
    chart_arrow(ax, (0.745, 0.535), (0.745, 0.505), color=MEGHNA_COLOR)

    chart_box(ax, 0.035, 0.355, 0.44, 0.145,
              r"2. Full-matrix statistics: $i,j\in\{0,\ldots,T-1\}$" + "\n" +
              r"$\mu_h=\dfrac{1}{T^2}\sum_{i,j}\hat A_h(i,j)$" + "\n" +
              r"$\sigma_h=\sqrt{\dfrac{1}{T^2}\sum_{i,j}(\hat A_h(i,j)-\mu_h)^2}$" + "\n" +
              r"$\tau_h=\mu_h+K\sigma_h=\mu_h$ because $K=0$",
              face=OURS_LIGHT, edge=OURS_COLOR, fontsize=10.8)
    chart_box(ax, 0.525, 0.355, 0.44, 0.145,
              r"2. Content-square statistics: $C=\{1,\ldots,T-2\}$" + "\n" +
              r"$\mu_h^C=\dfrac{1}{|C|^2}\sum_{i,j\in C}J_h(i,j)$" + "\n" +
              r"$\sigma_h^C=\sqrt{\dfrac{1}{|C|^2}\sum_{i,j\in C}(J_h(i,j)-\mu_h^C)^2+10^{-8}}$" + "\n" +
              r"$\tau_h^C=\mu_h^C+0\cdot\sigma_h^C=\mu_h^C$",
              face=MEGHNA_LIGHT, edge=MEGHNA_COLOR, fontsize=10.8)
    chart_arrow(ax, (0.255, 0.355), (0.255, 0.325), color=OURS_COLOR)
    chart_arrow(ax, (0.745, 0.355), (0.745, 0.325), color=MEGHNA_COLOR)

    chart_box(ax, 0.035, 0.225, 0.44, 0.095,
              r"3. Binary head map (actual source behavior)" + "\n" +
              r"$\bar A_h(i,j)=\mathbf{1}[\hat A_h(i,j)\geq\tau_h]$" + "\n" +
              r"$w_h=\max_{i,j}\hat A_h(i,j)$",
              face=OURS_LIGHT, edge=OURS_COLOR, fontsize=11.3)
    chart_box(ax, 0.525, 0.225, 0.44, 0.095,
              r"3. Binary head map (strict threshold)" + "\n" +
              r"$\bar A_h^M(i,j)=\mathbf{1}[J_h(i,j)>\tau_h^C]$" + "\n" +
              r"$w_h^M=\max_{i,j}J_h(i,j)$",
              face=MEGHNA_LIGHT, edge=MEGHNA_COLOR, fontsize=11.3)
    chart_arrow(ax, (0.255, 0.225), (0.255, 0.195), color=OURS_COLOR)
    chart_arrow(ax, (0.745, 0.225), (0.745, 0.195), color=MEGHNA_COLOR)

    chart_box(ax, 0.035, 0.105, 0.44, 0.085,
              r"4. $A_{\mathrm{rfem}}=\sum_{h=1}^{H}w_h\bar A_h$" + "\n" +
              r"token score $r_j=A_{\mathrm{rfem}}(0,j)$; no final map normalization",
              face=OURS_LIGHT, edge=OURS_COLOR, fontsize=11.3)
    chart_box(ax, 0.525, 0.105, 0.44, 0.085,
              r"4. $M=\sum_{h=1}^{H}w_h^M\bar A_h^M$, then $M\leftarrow M/\max|M|$" + "\n" +
              r"set $M(0,0)=0$; token score $r_j^M=M(0,j)$",
              face=MEGHNA_LIGHT, edge=MEGHNA_COLOR, fontsize=11.3)
    chart_arrow(ax, (0.255, 0.105), (0.43, 0.065), color=OURS_COLOR)
    chart_arrow(ax, (0.745, 0.105), (0.57, 0.065), color=MEGHNA_COLOR)
    chart_box(ax, 0.36, 0.018, 0.28, 0.05,
              r"Side-by-side token bars $\longrightarrow$ compare retained tokens and top token",
              face="#FFF6DC", edge="#B8860B", fontsize=10.5, weight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(path: Path, rows: list[dict]) -> None:
    top_matches = sum(row["same_top_token"] == "yes" for row in rows)
    ours_average = float(np.mean([int(row["ours_tokens_retained"]) for row in rows]))
    meghna_average = float(np.mean([int(row["meghna_tokens_retained"]) for row in rows]))
    lines = [
        "# Exact-source BERT RFEM comparison: TRDP1 vs Meghna",
        "",
        "## What was executed",
        "",
        "The same cached `textattack/bert-base-uncased-SST-2` model, the same ten TRDP1 sentences, and the same forward-pass attention tensors were used for both methods. The two preserved source files were verified by SHA-256 before execution and were not edited.",
        "",
        "Meghna's supplied function fixes the sigma multiplier to zero, so the exact comparison uses **K = 0** on both sides. Every sentence has one side-by-side figure containing the prediction, all displayed token positions and scores, method settings, and all 12 heads' actual mean, standard deviation, threshold, weight, and retained-entry count.",
        "",
        "The bars use a within-method relative scale only for visibility. Every label also prints the method's native final score. `token_scores.csv` retains the same numerical values at higher precision.",
        "",
        "## Result summary",
        "",
        f"- Average displayed content tokens retained by our TRDP1 implementation: **{ours_average:.2f}**.",
        f"- Average displayed content tokens retained by Meghna's implementation: **{meghna_average:.2f}**.",
        f"- Same top displayed token: **{top_matches}/{len(rows)}** sentences.",
        "",
        "| Sentence | Gold | Prediction | Our retained | Meghna retained | Our top token | Meghna top token | Same top? |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sentence_id']} | {row['gold_label']} | {row['prediction']} ({float(row['prediction_probability']):.4f}) | "
            f"{row['ours_tokens_retained']}/{row['displayed_tokens']} | "
            f"{row['meghna_tokens_retained']}/{row['displayed_tokens']} | `{row['ours_top_token']}` | "
            f"`{row['meghna_top_token']}` | {row['same_top_token']} |"
        )
    lines.extend([
        "",
        "## Equations used in the implementation chart",
        "",
        "The symbols follow the TRDP1 report: A is an attention matrix, I is the identity matrix, h is the head, l is the layer, T is the number of tokens including `[CLS]` and `[SEP]`, μ is the mean, σ is the standard deviation, τ is the threshold, and w is the head weight.",
        "",
        "### Our original TRDP1 code",
        "",
        "Each layer adds the identity and is row-normalized. Rollout is multiplied in execution order:",
        "",
        "Nₕ⁽ˡ⁾ = (Aₕ⁽ˡ⁾ + I) / row_sum(Aₕ⁽ˡ⁾ + I)",
        "",
        "Âₕ = Nₕ⁽¹²⁾ Nₕ⁽¹¹⁾ ⋯ Nₕ⁽¹⁾",
        "",
        "The mean and standard deviation use the full T × T rollout, including special-token rows and columns. With K = 0, τₕ = μₕ. The exact source creates a binary map using Âₕ(i,j) ≥ τₕ.",
        "",
        "### Meghna's supplied code",
        "",
        "It starts at Python layer index 1, meaning encoder layers 2 through 12, adds I without row normalization, and multiplies:",
        "",
        "Jₕ = (Aₕ⁽²⁾ + I)(Aₕ⁽³⁾ + I) ⋯ (Aₕ⁽¹²⁾ + I)",
        "",
        "Its μ and σ use only the content-to-content square C × C, where C excludes `[CLS]` and `[SEP]`. It also sets K = 0, but uses the strict test Jₕ(i,j) > μₕᶜ.",
        "",
        "### Aggregation and read-out",
        "",
        "Both code paths use each pre-filtered rollout's maximum as the head weight and sum the weighted binary maps. Our code reads row 0 without a final normalization. Meghna divides the aggregate by its maximum absolute value, sets the `[CLS]` self-cell to zero, and then reads row 0.",
        "",
        "## Interpretation",
        "",
        "This is an exact implementation-versus-implementation comparison. It does **not** isolate the content-only statistics as the only cause, because the methods also differ in layer range, row normalization, multiplication order, threshold operator, and final normalization. A controlled one-variable ablation would be required to measure only the effect of excluding special-token cells.",
        "",
        "The preserved TRDP1 report describes a value-preserving filtered map, but the preserved executable TRDP1 function actually returns a binary 0/1 mask. The chart reports the behavior that was executed while retaining the report's symbols.",
        "",
        "No separate matrix visualization was generated in this run, as requested.",
        "",
        "The supplied attachment has mixed top-level indentation and is not directly importable as a standalone module. The runner preserves its bytes and normalizes indentation only in memory to load the same four function bodies; no statement or formula is changed.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def tensor_diagnostics(rollout, means, stds, thresholds, binary, weights, stats_cells) -> dict:
    return {
        "rollout": rollout,
        "means": means,
        "stds": stds,
        "thresholds": thresholds,
        "binary": binary,
        "weights": weights,
        "stats_cells": int(stats_cells),
    }


def main() -> int:
    args = parse_args()
    verify_sources()
    if not torch.cuda.is_available():
        raise RuntimeError("Meghna's unchanged code calls .cuda(); CUDA is required for exact execution")
    device = torch.device("cuda")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or ROOT / "outputs" / f"simple_comparison_{timestamp}").resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty output directory: {output}")
    figures = output / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    sentences, ours_namespace = load_trdp1_contract()
    if args.sentence_ids:
        selected = {value.strip() for value in args.sentence_ids.split(",") if value.strip()}
        sentences = [item for item in sentences if item[0] in selected]
    if not sentences:
        raise ValueError("No sentences selected")

    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, output_attentions=True, attn_implementation="eager",
        use_safetensors=False, local_files_only=True,
    ).to(device)
    model.eval()

    MeghnaRFEM = load_meghna_class()
    meghna_runner = MeghnaRFEM()
    meghna_runner.model = model

    save_implementation_chart(figures / "implementation_flowchart.png")
    summary_rows: list[dict] = []
    token_rows: list[dict] = []
    head_rows: list[dict] = []
    for sentence_id, text, gold_label in sentences:
        encoded = tokenizer(text, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        model_inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            model_output = model(**model_inputs, output_attentions=True, return_dict=True)
        if model_output.attentions is None:
            raise RuntimeError("Model did not return attentions")

        head_rollouts, _ = ours_namespace["rfem_per_head_rollout"](model_output.attentions)
        head_masks, means, stds, thresholds = ours_namespace["rfem_k_sigma_filter"](head_rollouts, k=0.0)
        ours_aggregate, ours_weights = ours_namespace["rfem_aggregate_heads_weighted"](head_masks, head_rollouts)
        ours_scores = ours_aggregate[0].detach().cpu().numpy()
        ours_diag = tensor_diagnostics(
            head_rollouts, means, stds, thresholds, head_masks, ours_weights,
            head_rollouts.shape[-1] ** 2,
        )

        expose_attention_getters(model, model_output.attentions)
        with torch.no_grad():
            meghna_scores_tensor = meghna_runner.generate_rfem(
                model_inputs["input_ids"], model_inputs["attention_mask"]
            )
        meghna_scores = meghna_scores_tensor.squeeze(0).detach().cpu().numpy()
        meghna_diag = meghna_diagnostics(model_output.attentions, model_inputs["attention_mask"])
        if not torch.equal(meghna_diag["binary"], meghna_runner.binary_map[0]):
            raise RuntimeError(f"Meghna diagnostic mask mismatch for {sentence_id}")

        display = [
            index for index, token in enumerate(tokens)
            if token not in SPECIAL_TOKENS and token not in PUNCTUATION
        ]
        labels = [clean_token(tokens[index]) for index in display]
        ours_display = ours_scores[display]
        meghna_display = meghna_scores[display]
        ours_top_index = int(np.argmax(ours_display))
        meghna_top_index = int(np.argmax(meghna_display))
        prediction_index = int(model_output.logits.argmax(dim=-1).item())
        prediction = "POS" if prediction_index == 1 else "NEG"
        probability = float(torch.softmax(model_output.logits, dim=-1)[0, prediction_index].item())

        save_side_by_side(
            sentence_id=sentence_id, text=text, gold_label=gold_label,
            prediction=prediction, probability=probability, all_tokens=tokens,
            display_positions=display, display_labels=labels, ours=ours_display,
            meghna=meghna_display, ours_diagnostics=ours_diag,
            meghna_diagnostics_values=meghna_diag,
            output=figures / f"{sentence_id}_side_by_side.png",
        )

        summary_rows.append({
            "sentence_id": sentence_id,
            "gold_label": gold_label,
            "prediction": prediction,
            "prediction_probability": f"{probability:.8f}",
            "total_model_tokens": len(tokens),
            "displayed_tokens": len(display),
            "ours_tokens_retained": int((ours_display > 0).sum()),
            "meghna_tokens_retained": int((meghna_display > 0).sum()),
            "ours_top_token": labels[ours_top_index],
            "ours_top_raw_score": f"{float(ours_display[ours_top_index]):.10f}",
            "meghna_top_token": labels[meghna_top_index],
            "meghna_top_raw_score": f"{float(meghna_display[meghna_top_index]):.10f}",
            "same_top_token": "yes" if ours_top_index == meghna_top_index else "no",
        })
        ours_rel = relative(ours_display)
        meghna_rel = relative(meghna_display)
        for local_index, token_index in enumerate(display):
            token_rows.append({
                "sentence_id": sentence_id,
                "token_position": token_index,
                "token": tokens[token_index],
                "ours_raw_score": f"{float(ours_display[local_index]):.10f}",
                "ours_relative_score": f"{float(ours_rel[local_index]):.10f}",
                "meghna_raw_score": f"{float(meghna_display[local_index]):.10f}",
                "meghna_relative_score": f"{float(meghna_rel[local_index]):.10f}",
            })
        for method, diag, stats_region, operator, layers in (
            ("ours_trdp1", ours_diag, "full_TxT", ">=", "1-12"),
            ("meghna", meghna_diag, "content_square", ">", "2-12"),
        ):
            total_cells = int(diag["binary"].shape[-1] ** 2)
            for head_index in range(12):
                head_rows.append({
                    "sentence_id": sentence_id,
                    "method": method,
                    "head": head_index + 1,
                    "layers_used": layers,
                    "stats_region": stats_region,
                    "stats_cells": int(diag["stats_cells"]),
                    "threshold_operator": operator,
                    "k": "0.0",
                    "mean": f"{float(diag['means'][head_index].item()):.10f}",
                    "std": f"{float(diag['stds'][head_index].item()):.10f}",
                    "threshold": f"{float(diag['thresholds'][head_index].item()):.10f}",
                    "weight": f"{float(diag['weights'][head_index].item()):.10f}",
                    "kept_entries": int((diag["binary"][head_index] > 0).sum().item()),
                    "total_matrix_entries": total_cells,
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
        "comparison_k": 0.0,
        "our_source_sha256": sha256(OUR_SOURCE),
        "meghna_source_sha256": sha256(MEGHNA_SOURCE),
        "source_files_unchanged": True,
        "figures": "ten enriched side-by-side token figures plus one implementation flowchart",
        "matrix_visualizations": False,
        "adapter_note": "Runtime get_attn accessors expose Hugging Face returned attentions to Meghna's unchanged methods.",
        "diagnostic_note": "Reported Meghna intermediates are independently recomputed from the same tensors and asserted equal to her exact binary map.",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
