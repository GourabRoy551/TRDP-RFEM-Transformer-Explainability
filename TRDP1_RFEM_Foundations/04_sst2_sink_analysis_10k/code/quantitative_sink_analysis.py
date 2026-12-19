"""Quantitative sink-behavior validation for RFEM on SST-2.

This script is intentionally self-contained inside sst2_quantitative_analysis.
It reuses the RFEM math from the existing project, but does not import or
modify the plotting pipelines.

Default goal:
    Evaluate SST-2 dev examples and quantify whether CLS/special-token sink
    behavior is consistent at dataset scale.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import rcParams
from transformers import BertForSequenceClassification, BertTokenizer


MODEL_NAME = "textattack/bert-base-uncased-SST-2"
DEFAULT_K_VALUES = [0.0, 0.3, 0.5, 1.0]
AOPC_DEFAULT_K_FRACTIONS = [0.10, 0.20, 0.30, 0.50]
SPECIAL_TOKENS = ("[CLS]", "[SEP]", "[PAD]")
PUNCT_SET = set(".,!?;:'\"()-")
EPS = 1e-12

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data" / "SST-2"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"

PLOT_DPI = 180
PLOT_FONT = 13
PLOT_TITLE = 16

rcParams.update(
    {
        "font.size": PLOT_FONT,
        "axes.titlesize": PLOT_TITLE,
        "axes.labelsize": PLOT_FONT,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": PLOT_DPI,
        "savefig.dpi": PLOT_DPI,
        "savefig.bbox": "tight",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantitatively validate sink behavior on SST-2."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to extracted SST-2 directory.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="dev",
        help="SST-2 split to evaluate when --split-file is not provided.",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Optional custom TSV file to evaluate instead of train/dev/test.",
    )
    parser.add_argument(
        "--split-name",
        default=None,
        help="Display name for --split-file. Defaults to the TSV filename stem.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root folder where timestamped output folders are written.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional output folder name. Defaults to quant_sink_<timestamp>.",
    )
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="HuggingFace model name or local path.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap for quick runs. Default evaluates the full split.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Tokenizer max length.",
    )
    parser.add_argument(
        "--k-values",
        type=float,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="K values for RFEM K-sigma filtering.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for model inference.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip PDF figure generation.",
    )
    parser.add_argument(
        "--faithfulness",
        action="store_true",
        help="Run optional deletion-style masked-token faithfulness checks.",
    )
    parser.add_argument(
        "--mask-top-k",
        type=int,
        default=3,
        help="Number of top content tokens to mask for optional faithfulness.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="When --no-progress-bar is used, print progress every N examples.",
    )
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable the inline progress bar and use periodic progress messages instead.",
    )
    parser.add_argument(
        "--diagnostic-layer",
        type=int,
        default=1,
        help="1-based layer index for raw/A+I/A_norm diagnostic matrices.",
    )
    parser.add_argument(
        "--diagnostic-head",
        type=int,
        default=1,
        help="1-based head index for raw/A+I/A_norm and histogram diagnostics.",
    )
    parser.add_argument(
        "--diagnostic-k",
        type=float,
        default=0.5,
        help="K value used for diagnostic histogram threshold lines and example RFEM bars.",
    )
    parser.add_argument(
        "--diagnostic-pdf-examples",
        type=int,
        default=12,
        help="Number of per-example qualitative diagnostic PDF sets to save.",
    )
    parser.add_argument(
        "--aopc",
        action="store_true",
        help="Compute AOPC comprehensiveness and sufficiency faithfulness metrics (ERASER standard).",
    )
    parser.add_argument(
        "--aopc-k-fractions",
        type=float,
        nargs="+",
        default=AOPC_DEFAULT_K_FRACTIONS,
        help="Content-token fraction bins for AOPC (default: 0.10 0.20 0.30 0.50).",
    )
    parser.add_argument(
        "--aopc-max-examples",
        type=int,
        default=1000,
        help="Max examples for AOPC computation. 0 = all. Default 1000 (keeps runtime ~8 min).",
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_with_attentions(model_name: str) -> BertForSequenceClassification:
    """Load BERT with an attention backend that can return attention matrices."""
    try:
        return BertForSequenceClassification.from_pretrained(
            model_name,
            attn_implementation="eager",
            output_attentions=True,
        )
    except TypeError:
        model = BertForSequenceClassification.from_pretrained(
            model_name,
            output_attentions=True,
        )
        if hasattr(model.config, "_attn_implementation"):
            model.config._attn_implementation = "eager"
        if hasattr(model.config, "attn_implementation"):
            model.config.attn_implementation = "eager"
        return model


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:4.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes:02d}:{sec:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{sec:02d}"


def render_progress_bar(
    current: int,
    total: int,
    started_at: float,
    *,
    prefix: str = "Processing",
    width: int = 34,
) -> None:
    if total <= 0:
        return
    current = min(max(current, 0), total)
    fraction = current / total
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.time() - started_at
    rate = current / elapsed if elapsed > EPS else 0.0
    remaining = (total - current) / rate if rate > EPS else 0.0
    message = (
        f"\r{prefix}: [{bar}] "
        f"{current:>4}/{total:<4} "
        f"{fraction * 100:6.2f}% "
        f"elapsed {format_seconds(elapsed)} "
        f"eta {format_seconds(remaining)}"
    )
    sys.stdout.write(message)
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def make_run_dir(output_root: Path, run_name: str | None) -> Path:
    if run_name is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"quant_sink_{stamp}"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    return run_dir


def load_sst2_split(
    data_dir: Path,
    split: str,
    max_examples: int | None,
    split_file: Path | None = None,
    split_name: str | None = None,
) -> list[dict[str, Any]]:
    path = split_file if split_file is not None else data_dir / f"{split}.tsv"
    display_split = split_name or (path.stem if split_file is not None else split)
    if not path.exists():
        raise FileNotFoundError(f"SST-2 split file not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for line_idx, row in enumerate(reader):
            item = {
                "example_id": line_idx,
                "sentence": (row.get("sentence") or "").strip(),
                "split": display_split,
            }
            if "label" in row and row.get("label", "").strip() != "":
                item["label"] = int(row["label"])
            else:
                item["label"] = None
            if "index" in row:
                item["source_index"] = row["index"]
            elif "source_row_id" in row:
                item["source_index"] = row["source_row_id"]
            else:
                item["source_index"] = str(line_idx)
            rows.append(item)
            if max_examples is not None and len(rows) >= max_examples:
                break
    return rows


def token_category(token: str) -> str:
    if token in SPECIAL_TOKENS:
        return "special"
    if token in PUNCT_SET:
        return "punct"
    return "content"


def category_indices(tokens: list[str]) -> dict[str, list[int]]:
    indices = {"special": [], "punct": [], "content": []}
    for idx, token in enumerate(tokens):
        indices[token_category(token)].append(idx)
    return indices


def safe_share(value: float, total: float) -> float:
    return value / total if total > EPS else 0.0


def normalized_entropy(values: np.ndarray) -> tuple[float, float]:
    clipped = np.maximum(values.astype(float), 0.0)
    total = float(clipped.sum())
    if total <= EPS:
        return 0.0, 0.0
    p = clipped / total
    p = p[p > EPS]
    entropy = float(-(p * np.log(p)).sum())
    norm = entropy / math.log(len(values)) if len(values) > 1 else 0.0
    effective_tokens = float(math.exp(entropy))
    return norm, effective_tokens


def row_sink_metrics(row: torch.Tensor, tokens: list[str]) -> dict[str, Any]:
    values = row.detach().float().cpu().numpy()
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    cats = category_indices(tokens)

    special_mass = float(values[cats["special"]].sum()) if cats["special"] else 0.0
    punct_mass = float(values[cats["punct"]].sum()) if cats["punct"] else 0.0
    content_mass = float(values[cats["content"]].sum()) if cats["content"] else 0.0
    cls_self_value = float(values[0]) if len(values) else 0.0
    sep_indices = [i for i, token in enumerate(tokens) if token == "[SEP]"]
    sep_value = float(values[sep_indices].sum()) if sep_indices else 0.0

    if len(values):
        top_idx = int(values.argmax())
        top_value = float(values[top_idx])
        top_token = tokens[top_idx]
        top_cat = token_category(top_token)
    else:
        top_idx = -1
        top_value = 0.0
        top_token = ""
        top_cat = "none"

    content_values = values[cats["content"]] if cats["content"] else np.asarray([])
    special_values = values[cats["special"]] if cats["special"] else np.asarray([])
    top_content_value = float(content_values.max()) if content_values.size else 0.0
    top_special_value = float(special_values.max()) if special_values.size else 0.0
    special_to_content_top_ratio = top_special_value / (top_content_value + EPS)

    row_nonzero_count = int((values > EPS).sum())
    content_nonzero_count = int((content_values > EPS).sum()) if content_values.size else 0
    special_nonzero_count = int((special_values > EPS).sum()) if special_values.size else 0

    entropy, effective_tokens = normalized_entropy(values)
    content_count = len(cats["content"])
    special_count = len(cats["special"])

    return {
        "token_count": len(tokens),
        "content_token_count": content_count,
        "special_token_count": special_count,
        "punct_token_count": len(cats["punct"]),
        "row_total_mass": total,
        "cls_self_value": cls_self_value,
        "sep_value": sep_value,
        "special_mass": special_mass,
        "punct_mass": punct_mass,
        "content_mass": content_mass,
        "cls_self_share": safe_share(cls_self_value, total),
        "sep_share": safe_share(sep_value, total),
        "special_share": safe_share(special_mass, total),
        "punct_share": safe_share(punct_mass, total),
        "content_share": safe_share(content_mass, total),
        "row_nonzero_count": row_nonzero_count,
        "row_nonzero_rate": row_nonzero_count / len(values) if len(values) else 0.0,
        "content_nonzero_count": content_nonzero_count,
        "content_survival_rate": content_nonzero_count / content_count if content_count else 0.0,
        "special_nonzero_count": special_nonzero_count,
        "special_survival_rate": special_nonzero_count / special_count if special_count else 0.0,
        "top_idx": top_idx,
        "top_token": top_token,
        "top_category": top_cat,
        "top_value": top_value,
        "top_is_special": int(top_cat == "special"),
        "top_is_content": int(top_cat == "content"),
        "top_content_value": top_content_value,
        "top_special_value": top_special_value,
        "special_to_content_top_ratio": special_to_content_top_ratio,
        "normalized_entropy": entropy,
        "effective_tokens": effective_tokens,
    }


def diagnostic_stage_matrices(
    attn_all: torch.Tensor,
    layer_idx: int,
    head_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return raw, A+I, and row-normalized A+I for one layer/head."""
    _, _, seq_len, _ = attn_all.shape
    identity = torch.eye(seq_len, device=attn_all.device, dtype=attn_all.dtype)
    raw = attn_all[layer_idx, head_idx]
    plus_i = raw + identity
    norm = plus_i / plus_i.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    return raw, plus_i, norm


def build_diagnostic_stage_rows(
    item: dict[str, Any],
    tokens: list[str],
    pred: int,
    probs: torch.Tensor,
    matrices: dict[str, torch.Tensor],
    layer_number: int,
    head_number: int,
) -> list[dict[str, Any]]:
    """Per-example metrics for construction-stage diagnostic matrices."""
    rows = []
    for name, matrix in matrices.items():
        mat_cpu = matrix.detach().float().cpu()
        row_metrics = row_sink_metrics(mat_cpu[0], tokens)
        rows.append(
            add_common_fields(
                {
                    "diagnostic_matrix": name,
                    "layer": layer_number,
                    "head": head_number,
                    "matrix_mean": float(mat_cpu.mean().item()),
                    "matrix_std": float(mat_cpu.std(unbiased=False).item()),
                    "matrix_min": float(mat_cpu.min().item()),
                    "matrix_max": float(mat_cpu.max().item()),
                    **row_metrics,
                },
                item,
                tokens,
                pred,
                probs,
            )
        )
    return rows


def non_special_matrix_values(matrix: torch.Tensor, tokens: list[str]) -> np.ndarray:
    keep = [
        idx
        for idx, token in enumerate(tokens)
        if token not in SPECIAL_TOKENS
    ]
    if not keep:
        return np.asarray([], dtype=float)
    mat_np = matrix.detach().float().cpu().numpy()
    return mat_np[np.ix_(keep, keep)].reshape(-1)


def build_histogram_diagnostic_rows(
    item: dict[str, Any],
    tokens: list[str],
    head_rollouts: torch.Tensor,
    head_idx: int,
    k_values: list[float],
) -> list[dict[str, Any]]:
    """Histogram-style rollout distribution metrics for one diagnostic head."""
    mat = head_rollouts[head_idx].detach().float().cpu()
    full_values = mat.numpy().reshape(-1)
    non_special_values = non_special_matrix_values(mat, tokens)
    full_mu = float(full_values.mean())
    full_sigma = float(full_values.std())
    ns_mean = float(non_special_values.mean()) if non_special_values.size else 0.0
    ns_std = float(non_special_values.std()) if non_special_values.size else 0.0

    rows = []
    for k_value in k_values:
        threshold = full_mu + float(k_value) * full_sigma
        rows.append(
            {
                "split": item["split"],
                "example_id": item["example_id"],
                "source_index": item.get("source_index", ""),
                "label": "" if item.get("label") is None else int(item["label"]),
                "k": float(k_value),
                "head": head_idx + 1,
                "token_count": len(tokens),
                "full_value_count": len(full_values),
                "non_special_value_count": int(non_special_values.size),
                "full_mu": full_mu,
                "full_sigma": full_sigma,
                "threshold": threshold,
                "full_ge_threshold_pct": float((full_values >= threshold).mean() * 100.0),
                "non_special_mean": ns_mean,
                "non_special_std": ns_std,
                "non_special_ge_threshold_pct": float((non_special_values >= threshold).mean() * 100.0)
                if non_special_values.size
                else 0.0,
                "histogram_exclusion": "[CLS]/[SEP]/[PAD] rows and columns excluded from histogram values only",
                "sentence": item["sentence"],
                "tokens": " ".join(tokens),
            }
        )
    return rows


def attention_rollout(attn_all: torch.Tensor) -> torch.Tensor:
    """Standard rollout: mean heads, add identity, row-normalize, multiply."""
    layers, _, seq_len, _ = attn_all.shape
    device = attn_all.device
    dtype = attn_all.dtype
    rollout = torch.eye(seq_len, device=device, dtype=dtype)
    identity = torch.eye(seq_len, device=device, dtype=dtype)
    for layer_idx in range(layers):
        a = attn_all[layer_idx].mean(dim=0)
        a_plus_i = a + identity
        a_norm = a_plus_i / a_plus_i.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        rollout = a_norm @ rollout
    return rollout


def rfem_per_head_rollout(attn_all: torch.Tensor) -> torch.Tensor:
    """Per-head rollout: heads kept separate, add identity, normalize, multiply."""
    layers, heads, seq_len, _ = attn_all.shape
    device = attn_all.device
    dtype = attn_all.dtype
    identity = torch.eye(seq_len, device=device, dtype=dtype)
    head_rollouts = []
    for head_idx in range(heads):
        mat = torch.eye(seq_len, device=device, dtype=dtype)
        for layer_idx in range(layers):
            a_raw = attn_all[layer_idx, head_idx]
            a_plus_i = a_raw + identity
            a_norm = a_plus_i / a_plus_i.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            mat = a_norm @ mat
        head_rollouts.append(mat)
    return torch.stack(head_rollouts, dim=0)


def rfem_k_sigma_filter(
    head_rollouts: torch.Tensor, k_value: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Value-preserving K-sigma filter."""
    head_masks = []
    means = []
    stds = []
    thresholds = []
    for head_idx in range(head_rollouts.shape[0]):
        r_h = head_rollouts[head_idx]
        mu_h = r_h.mean()
        sigma_h = r_h.std(unbiased=False)
        threshold_h = mu_h + k_value * sigma_h
        mask_h = torch.where(r_h >= threshold_h, r_h, torch.zeros_like(r_h))
        head_masks.append(mask_h)
        means.append(mu_h)
        stds.append(sigma_h)
        thresholds.append(threshold_h)
    return (
        torch.stack(head_masks),
        torch.stack(means),
        torch.stack(stds),
        torch.stack(thresholds),
    )


def rfem_aggregate_heads_weighted(
    head_masks: torch.Tensor, head_rollouts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted RFEM aggregate: sum_h max(A_hat_h) * A_bar_h."""
    heads = head_masks.shape[0]
    weights = torch.stack([head_rollouts[h].max() for h in range(heads)])
    aggregate = (weights.view(heads, 1, 1) * head_masks).sum(dim=0)
    return aggregate, weights


def model_forward_with_attentions(
    model: BertForSequenceClassification,
    tokenizer: BertTokenizer,
    text: str,
    device: torch.device,
    max_length: int,
) -> tuple[list[str], dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    if not outputs.attentions:
        raise RuntimeError(
            "The model did not return attention matrices. This usually means "
            "Transformers loaded an attention backend such as sdpa, which does "
            "not support output_attentions=True for this model. The script "
            "tries to force attn_implementation='eager'; if this still fails, "
            "upgrade transformers or use a version that supports eager attention."
        )
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].detach().cpu())
    attn_all = torch.stack(outputs.attentions, dim=0).squeeze(1)
    probs = torch.softmax(outputs.logits.squeeze(0), dim=-1)
    pred = int(probs.argmax().item())
    return tokens, inputs, attn_all, outputs.logits.squeeze(0), probs


def add_common_fields(
    base: dict[str, Any],
    item: dict[str, Any],
    tokens: list[str],
    pred: int,
    probs: torch.Tensor,
) -> dict[str, Any]:
    label = item.get("label")
    pred_prob = float(probs[pred].item())
    if label is None:
        gold_prob = ""
        correct = ""
    else:
        gold_prob = float(probs[int(label)].item())
        correct = int(pred == int(label))
    return {
        **base,
        "split": item["split"],
        "example_id": item["example_id"],
        "source_index": item.get("source_index", ""),
        "sentence": item["sentence"],
        "label": "" if label is None else int(label),
        "prediction": pred,
        "prediction_name": "positive" if pred == 1 else "negative",
        "prediction_prob": pred_prob,
        "gold_prob": gold_prob,
        "correct": correct,
        "tokens": " ".join(tokens),
    }


def build_method_row(
    item: dict[str, Any],
    tokens: list[str],
    pred: int,
    probs: torch.Tensor,
    method: str,
    k_value: float | None,
    cls_row: torch.Tensor,
) -> dict[str, Any]:
    metrics = row_sink_metrics(cls_row, tokens)
    base = {
        "method": method,
        "k": "" if k_value is None else k_value,
    }
    return add_common_fields({**base, **metrics}, item, tokens, pred, probs)


def build_per_head_rows(
    item: dict[str, Any],
    tokens: list[str],
    k_value: float,
    head_masks: torch.Tensor,
    head_rollouts: torch.Tensor,
    means: torch.Tensor,
    stds: torch.Tensor,
    thresholds: torch.Tensor,
    weights: torch.Tensor,
) -> list[dict[str, Any]]:
    cats = category_indices(tokens)
    rows = []
    total_entries = head_masks.shape[-1] * head_masks.shape[-2]
    for head_idx in range(head_masks.shape[0]):
        mask = head_masks[head_idx].detach().cpu()
        row = mask[0].float().numpy()
        full_kept = int((mask.numpy() > EPS).sum())
        row_kept = int((row > EPS).sum())
        content_row_values = row[cats["content"]] if cats["content"] else np.asarray([])
        special_row_values = row[cats["special"]] if cats["special"] else np.asarray([])
        rows.append(
            {
                "split": item["split"],
                "example_id": item["example_id"],
                "source_index": item.get("source_index", ""),
                "label": "" if item.get("label") is None else int(item["label"]),
                "k": k_value,
                "head": head_idx + 1,
                "mu": float(means[head_idx].detach().cpu().item()),
                "sigma": float(stds[head_idx].detach().cpu().item()),
                "threshold": float(thresholds[head_idx].detach().cpu().item()),
                "weight": float(weights[head_idx].detach().cpu().item()),
                "head_rollout_max": float(head_rollouts[head_idx].detach().cpu().max().item()),
                "full_kept_count": full_kept,
                "full_kept_pct": full_kept / total_entries * 100.0,
                "cls_row_kept_count": row_kept,
                "cls_row_kept_pct": row_kept / len(row) * 100.0 if len(row) else 0.0,
                "cls_content_kept_count": int((content_row_values > EPS).sum())
                if content_row_values.size
                else 0,
                "cls_content_kept_rate": float((content_row_values > EPS).sum() / len(content_row_values))
                if content_row_values.size
                else 0.0,
                "cls_special_kept_count": int((special_row_values > EPS).sum())
                if special_row_values.size
                else 0,
                "cls_special_kept_rate": float((special_row_values > EPS).sum() / len(special_row_values))
                if special_row_values.size
                else 0.0,
            }
        )
    return rows


def rank_content_indices(row: torch.Tensor, tokens: list[str]) -> list[int]:
    values = row.detach().float().cpu().numpy()
    content = [idx for idx, token in enumerate(tokens) if token_category(token) == "content"]
    return sorted(content, key=lambda idx: values[idx], reverse=True)


def masked_forward_drop(
    model: BertForSequenceClassification,
    inputs: dict[str, torch.Tensor],
    positions_to_mask: list[int],
    original_pred: int,
    original_label: int | None,
    original_probs: torch.Tensor,
    tokenizer: BertTokenizer,
) -> dict[str, Any]:
    masked_inputs = {key: value.clone() for key, value in inputs.items()}
    mask_token_id = tokenizer.mask_token_id
    if mask_token_id is None:
        raise RuntimeError("Tokenizer has no mask token.")

    for position in positions_to_mask:
        masked_inputs["input_ids"][0, position] = mask_token_id

    with torch.no_grad():
        outputs = model(**masked_inputs, output_attentions=False)
    masked_probs = torch.softmax(outputs.logits.squeeze(0), dim=-1)
    pred_prob_drop = float(original_probs[original_pred].item() - masked_probs[original_pred].item())
    if original_label is None:
        gold_prob_after = ""
        gold_prob_drop = ""
    else:
        gold_prob_after = float(masked_probs[int(original_label)].item())
        gold_prob_drop = float(original_probs[int(original_label)].item() - gold_prob_after)
    return {
        "masked_prediction": int(masked_probs.argmax().item()),
        "masked_prediction_prob": float(masked_probs.max().item()),
        "original_pred_prob_after_mask": float(masked_probs[original_pred].item()),
        "original_pred_prob_drop": pred_prob_drop,
        "gold_prob_after_mask": gold_prob_after,
        "gold_prob_drop": gold_prob_drop,
    }


def compute_example_aopc(
    model: BertForSequenceClassification,
    tokenizer: BertTokenizer,
    inputs: dict[str, torch.Tensor],
    tokens: list[str],
    pred: int,
    probs: torch.Tensor,
    method_ranking_rows: list[tuple[str, float | None, torch.Tensor]],
    k_fractions: list[float],
    item: dict[str, Any],
) -> list[dict[str, Any]]:
    """AOPC comprehensiveness and sufficiency (ERASER benchmark standard).

    For each method ranking and each fraction k in k_fractions:
      - Comprehensiveness: mask top-k% content tokens with [MASK]; measure confidence drop.
      - Sufficiency: keep only top-k% content tokens (mask all others); measure confidence.
    AOPC = mean over fractions.

    Uses [MASK] replacement (ERASER/BERT standard). Only content tokens are ranked/masked.
    Special tokens and punctuation are never modified.
    """
    mask_id = tokenizer.mask_token_id
    if mask_id is None:
        raise RuntimeError("Tokenizer has no mask token.")

    original_prob = float(probs[pred].item())
    label = item.get("label")
    content_indices = [i for i, t in enumerate(tokens) if token_category(t) == "content"]
    n_content = len(content_indices)

    rows = []
    for method, k_value, cls_row in method_ranking_rows:
        base: dict[str, Any] = {
            "split": item["split"],
            "example_id": item["example_id"],
            "source_index": item.get("source_index", ""),
            "label": "" if label is None else int(label),
            "method": method,
            "k": "" if k_value is None else k_value,
            "n_content": n_content,
            "original_prob": original_prob,
        }

        if n_content == 0:
            rows.append({
                **base,
                "aopc_comp": 0.0,
                "aopc_suff": original_prob,
                "n_k_fractions": 0,
            })
            continue

        vals = cls_row.detach().float().cpu().numpy()
        ranked_content = sorted(content_indices, key=lambda i: vals[i], reverse=True)

        comp_list: list[float] = []
        suff_list: list[float] = []

        for frac in k_fractions:
            k = max(1, int(math.ceil(frac * n_content)))
            k = min(k, n_content)
            top_k_set = set(ranked_content[:k])

            # Comprehensiveness: mask top-k content tokens
            c_inp = {key: val.clone() for key, val in inputs.items()}
            for pos in top_k_set:
                c_inp["input_ids"][0, pos] = mask_id
            with torch.no_grad():
                c_probs = torch.softmax(
                    model(**c_inp, output_attentions=False).logits.squeeze(0), dim=-1
                )
            comp_list.append(original_prob - float(c_probs[pred].item()))

            # Sufficiency: mask all content tokens NOT in top-k
            s_inp = {key: val.clone() for key, val in inputs.items()}
            for pos in ranked_content:
                if pos not in top_k_set:
                    s_inp["input_ids"][0, pos] = mask_id
            with torch.no_grad():
                s_probs = torch.softmax(
                    model(**s_inp, output_attentions=False).logits.squeeze(0), dim=-1
                )
            suff_list.append(float(s_probs[pred].item()))

        aopc_comp = float(np.mean(comp_list)) if comp_list else 0.0
        aopc_suff = float(np.mean(suff_list)) if suff_list else original_prob

        row = {
            **base,
            "aopc_comp": aopc_comp,
            "aopc_suff": aopc_suff,
            "n_k_fractions": len(k_fractions),
        }
        for frac_idx, frac in enumerate(k_fractions):
            key = f"k{int(round(frac * 100)):02d}"
            row[f"comp_{key}"] = comp_list[frac_idx] if frac_idx < len(comp_list) else ""
            row[f"suff_{key}"] = suff_list[frac_idx] if frac_idx < len(suff_list) else ""
        rows.append(row)

    return rows


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=float), q))


def summarize_rows(
    rows: list[dict[str, Any]],
    group_keys: list[str],
    metrics: list[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k, "") for k in group_keys)
        grouped[key].append(row)

    summary_rows = []
    for key, group in sorted(grouped.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        out = {group_keys[i]: key[i] for i in range(len(group_keys))}
        out["n"] = len(group)
        for metric in metrics:
            vals = []
            for row in group:
                value = row.get(metric, "")
                if value == "" or value is None:
                    continue
                vals.append(float(value))
            if not vals:
                continue
            arr = np.asarray(vals, dtype=float)
            out[f"{metric}_mean"] = float(arr.mean())
            out[f"{metric}_std"] = float(arr.std(ddof=0))
            out[f"{metric}_min"] = float(arr.min())
            out[f"{metric}_p25"] = percentile(vals, 0.25)
            out[f"{metric}_median"] = percentile(vals, 0.50)
            out[f"{metric}_p75"] = percentile(vals, 0.75)
            out[f"{metric}_p90"] = percentile(vals, 0.90)
            out[f"{metric}_p95"] = percentile(vals, 0.95)
            out[f"{metric}_max"] = float(arr.max())
        summary_rows.append(out)
    return summary_rows


def write_csv(path: Path, rows: list[dict[str, Any]], preferred_fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if preferred_fields is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    else:
        fieldnames = preferred_fields[:]
        extra = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames and key not in extra:
                    extra.append(key)
        fieldnames.extend(extra)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def method_sort_key(method: str, k_value: Any) -> tuple[int, float]:
    if method == "vanilla":
        return (0, -1.0)
    if method == "rollout":
        return (1, -1.0)
    try:
        return (2, float(k_value))
    except (TypeError, ValueError):
        return (2, 999.0)


def method_display(method: str, k_value: Any) -> str:
    if method == "vanilla":
        return "Vanilla"
    if method == "rollout":
        return "Rollout"
    return f"RFEM K={float(k_value):g}"


def ordered_method_groups(rows: list[dict[str, Any]]) -> list[tuple[str, Any, str]]:
    keys = {(row["method"], row.get("k", "")) for row in rows}
    ordered = sorted(keys, key=lambda mk: method_sort_key(mk[0], mk[1]))
    return [(method, k_value, method_display(method, k_value)) for method, k_value in ordered]


def values_for(rows: list[dict[str, Any]], method: str, k_value: Any, metric: str) -> list[float]:
    vals = []
    for row in rows:
        if row["method"] == method and str(row.get("k", "")) == str(k_value):
            value = row.get(metric, "")
            if value != "" and value is not None:
                vals.append(float(value))
    return vals


def save_pdf(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def annotate_boxplot_means(ax: plt.Axes, data: list[list[float]], fmt: str = "{:.3f}") -> None:
    y_min, y_max = ax.get_ylim()
    y_span = max(y_max - y_min, EPS)
    for idx, values in enumerate(data, start=1):
        if not values:
            continue
        mean_value = float(np.mean(values))
        y_text = min(y_max - 0.03 * y_span, mean_value + 0.035 * y_span)
        ax.scatter(idx, mean_value, marker="D", s=36, color="black", zorder=3)
        ax.text(
            idx,
            y_text,
            f"mean\n{fmt.format(mean_value)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
        )


def save_annotated_value_matrix(
    fig_dir: Path,
    filename: str,
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    cbar_label: str = "Value",
    value_fmt: str = "{:.3f}",
    cmap: str = "YlGnBu",
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    fig_width = max(10, len(col_labels) * 1.7)
    fig_height = max(4.8, len(row_labels) * 0.72 + 2.0)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_title(title, fontweight="bold", pad=14)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = float(matrix[row_idx, col_idx])
            text_color = "white" if value > (vmin + (vmax - vmin) * 0.58) else "black"
            ax.text(
                col_idx,
                row_idx,
                value_fmt.format(value),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color=text_color,
            )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Method")
    fig.tight_layout()
    save_pdf(fig, fig_dir / filename)


def save_token_matrix_heatmap(
    path: Path,
    matrix: torch.Tensor | np.ndarray,
    tokens: list[str],
    title: str,
    cmap: str = "Reds",
    annotate: bool = True,
) -> None:
    if isinstance(matrix, torch.Tensor):
        matrix_np = matrix.detach().float().cpu().numpy()
    else:
        matrix_np = np.asarray(matrix, dtype=float)

    seq_len = matrix_np.shape[0]
    fig_width = max(9, seq_len * 0.62)
    fig_height = max(7, seq_len * 0.52)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(matrix_np, aspect="auto", cmap=cmap, interpolation="nearest")

    mu = float(matrix_np.mean())
    sigma = float(matrix_np.std())
    ax.set_title(f"{title}\nmu={mu:.5f}, sigma={sigma:.5f}", fontweight="bold", pad=12)
    ax.set_xlabel("Source token j")
    ax.set_ylabel("Target token i")
    short_tokens = [token[:12] for token in tokens]
    ax.set_xticks(np.arange(seq_len))
    ax.set_xticklabels(short_tokens, rotation=50, ha="right", fontsize=9)
    ax.set_yticks(np.arange(seq_len))
    ax.set_yticklabels(short_tokens, fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Attention value")

    if annotate and seq_len <= 32:
        max_value = float(matrix_np.max()) if matrix_np.size else 1.0
        for row_idx in range(seq_len):
            for col_idx in range(seq_len):
                value = float(matrix_np[row_idx, col_idx])
                ax.text(
                    col_idx,
                    row_idx,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > max_value * 0.55 else "black",
                )

    fig.tight_layout()
    save_pdf(fig, path)


def save_histogram_pdf(
    path: Path,
    values: np.ndarray,
    mu: float,
    threshold: float,
    k_value: float,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=40, color="#9ecae1", edgecolor="white")
    ax.axvline(mu, linestyle="--", linewidth=2, color="#1f77b4", label=f"mean full-matrix mu={mu:.4f}")
    ax.axvline(
        threshold,
        linestyle="-",
        linewidth=2.5,
        color="#d62728",
        label=f"mean threshold K={k_value:g}: {threshold:.4f}",
    )
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_xlabel("Rolled attention value")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    save_pdf(fig, path)


def save_example_bar_comparison(
    path: Path,
    tokens: list[str],
    rows_by_method: dict[str, torch.Tensor],
    title: str,
) -> None:
    keep = [
        idx
        for idx, token in enumerate(tokens)
        if token_category(token) != "punct"
    ]
    labels = [tokens[idx] for idx in keep]
    if not labels:
        return

    fig, axes = plt.subplots(
        len(rows_by_method),
        1,
        figsize=(max(10, len(labels) * 0.72), 3.2 * len(rows_by_method)),
        sharex=True,
    )
    if len(rows_by_method) == 1:
        axes = [axes]

    colors = {
        "Vanilla": "#ff7f0e",
        "Rollout": "#1f77b4",
        "RFEM": "#2ca02c",
    }
    x = np.arange(len(labels))
    for ax, (method, row) in zip(axes, rows_by_method.items()):
        values = row.detach().float().cpu().numpy()[keep]
        ax.bar(x, values, color=colors.get(method.split()[0], "#666666"))
        ax.set_title(method, fontweight="bold")
        ax.set_ylabel("CLS-row score")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        top_idx = int(values.argmax()) if len(values) else -1
        for idx, value in enumerate(values):
            if idx == top_idx or value > values.max() * 0.55:
                ax.text(idx, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=45, ha="right")
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_pdf(fig, path)


def save_diagnostic_example_pdfs(
    run_dir: Path,
    payload: dict[str, Any],
    diagnostic_k: float,
) -> None:
    example_dir = run_dir / "diagnostic_examples" / f"example_{payload['example_id']:05d}"
    example_dir.mkdir(parents=True, exist_ok=True)
    tokens = payload["tokens"]

    save_token_matrix_heatmap(
        example_dir / "01_raw_L1H1_matrix.pdf",
        payload["raw_matrix"],
        tokens,
        "Raw Layer 1 Head 1 Attention",
        cmap="Reds",
    )
    save_token_matrix_heatmap(
        example_dir / "02_AplusI_L1H1_matrix.pdf",
        payload["plus_i_matrix"],
        tokens,
        "Layer 1 Head 1 Attention + Identity",
        cmap="Reds",
    )
    save_token_matrix_heatmap(
        example_dir / "03_Anorm_L1H1_matrix.pdf",
        payload["norm_matrix"],
        tokens,
        "Layer 1 Head 1 Row-Normalized Attention",
        cmap="Reds",
    )

    hist_values = non_special_matrix_values(payload["diagnostic_head_rollout"], tokens)
    if hist_values.size:
        save_histogram_pdf(
            example_dir / f"04_histogram_head1_K{diagnostic_k:g}.pdf",
            hist_values,
            payload["hist_mu"],
            payload["hist_threshold"],
            diagnostic_k,
            "Debug Head Rollout Histogram\n[CLS]/[SEP]/[PAD] excluded from histogram bars only",
        )

    save_example_bar_comparison(
        example_dir / f"05_cls_bar_comparison_K{diagnostic_k:g}.pdf",
        tokens,
        payload["bar_rows"],
        f"CLS-Row Qualitative Comparison\n{payload['sentence']}",
    )


def make_figures(
    run_dir: Path,
    example_rows: list[dict[str, Any]],
    per_head_rows: list[dict[str, Any]],
    faithfulness_rows: list[dict[str, Any]] | None,
) -> None:
    fig_dir = run_dir / "figures"
    groups = ordered_method_groups(example_rows)
    labels = [label for _, _, label in groups]

    # Matrix-style summary figures with visible values in every cell.
    matrix_metrics = [
        ("cls_self_share", "CLS self"),
        ("special_share", "Special"),
        ("content_share", "Content"),
        ("content_survival_rate", "Content survive"),
        ("row_nonzero_rate", "Row nonzero"),
        ("top_is_special", "Top special"),
        ("normalized_entropy", "Entropy"),
    ]
    metric_matrix = np.asarray(
        [
            [
                float(np.mean(values_for(example_rows, method, k_value, metric)))
                if values_for(example_rows, method, k_value, metric)
                else 0.0
                for metric, _ in matrix_metrics
            ]
            for method, k_value, _ in groups
        ],
        dtype=float,
    )
    save_annotated_value_matrix(
        fig_dir=fig_dir,
        filename="method_metric_value_matrix.pdf",
        matrix=metric_matrix,
        row_labels=labels,
        col_labels=[label for _, label in matrix_metrics],
        title="Mean Sink Metrics by Method",
        cbar_label="Mean value",
    )

    top_category_cols = ["special", "punct", "content"]
    top_category_matrix = []
    for method, k_value, _ in groups:
        subset = [
            row
            for row in example_rows
            if row["method"] == method and str(row.get("k", "")) == str(k_value)
        ]
        counts = Counter(row["top_category"] for row in subset)
        total = len(subset)
        top_category_matrix.append(
            [counts.get(category, 0) / total if total else 0.0 for category in top_category_cols]
        )
    save_annotated_value_matrix(
        fig_dir=fig_dir,
        filename="top_token_category_value_matrix.pdf",
        matrix=np.asarray(top_category_matrix, dtype=float),
        row_labels=labels,
        col_labels=["Top special", "Top punct", "Top content"],
        title="Top-Ranked Token Category Fractions",
        cbar_label="Fraction of examples",
        value_fmt="{:.2f}",
        cmap="YlOrRd",
    )

    # Sink share figure.
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, metric, title in [
        (axes[0], "cls_self_share", "CLS self share"),
        (axes[1], "special_share", "Special-token share"),
    ]:
        data = [values_for(example_rows, method, k_value, metric) for method, k_value, _ in groups]
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Share of CLS-row mass")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", rotation=35)
        annotate_boxplot_means(ax, data)
    fig.suptitle("Sink Mass by Method", fontsize=18, fontweight="bold")
    fig.tight_layout()
    save_pdf(fig, fig_dir / "sink_share_by_method.pdf")

    # Content survival.
    fig, ax = plt.subplots(figsize=(14, 7))
    means = []
    for method, k_value, _ in groups:
        vals = values_for(example_rows, method, k_value, "content_survival_rate")
        means.append(float(np.mean(vals)) if vals else 0.0)
    bars = ax.bar(labels, means, color="#2ca02c")
    ax.set_title("Content Token Survival by Method", fontweight="bold")
    ax.set_ylabel("Mean content-token survival rate")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=35)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center")
    fig.tight_layout()
    save_pdf(fig, fig_dir / "content_survival_by_method.pdf")

    # Top token category stacked bars.
    categories = ["special", "punct", "content"]
    colors = {"special": "#d62728", "punct": "#ff7f0e", "content": "#1f77b4"}
    bottoms = np.zeros(len(groups))
    fig, ax = plt.subplots(figsize=(14, 7))
    for cat in categories:
        pct_values = []
        for method, k_value, _ in groups:
            subset = [
                row
                for row in example_rows
                if row["method"] == method and str(row.get("k", "")) == str(k_value)
            ]
            count = sum(1 for row in subset if row.get("top_category") == cat)
            pct_values.append(count / len(subset) if subset else 0.0)
        ax.bar(labels, pct_values, bottom=bottoms, label=cat, color=colors[cat])
        for idx, value in enumerate(pct_values):
            if value >= 0.04:
                ax.text(
                    idx,
                    bottoms[idx] + value / 2,
                    f"{value * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="white" if cat in {"special", "content"} else "black",
                )
        bottoms += np.asarray(pct_values)
    ax.set_title("Top-Ranked Token Category by Method", fontweight="bold")
    ax.set_ylabel("Fraction of examples")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Top category")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    save_pdf(fig, fig_dir / "top_token_category_by_method.pdf")

    # RFEM K sparsity summary.
    rfem_rows = [row for row in example_rows if row["method"] == "rfem"]
    k_values = sorted({float(row["k"]) for row in rfem_rows})
    mean_content = [
        float(np.mean([float(row["content_survival_rate"]) for row in rfem_rows if float(row["k"]) == k]))
        for k in k_values
    ]
    mean_nonzero = [
        float(np.mean([float(row["row_nonzero_rate"]) for row in rfem_rows if float(row["k"]) == k]))
        for k in k_values
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(k_values, mean_content, marker="o", linewidth=2.5, label="CLS-row content survival")
    ax.plot(k_values, mean_nonzero, marker="s", linewidth=2.5, label="CLS-row nonzero rate")
    for x_value, y_value in zip(k_values, mean_content):
        ax.text(x_value, y_value + 0.035, f"{y_value:.2f}", ha="center", fontsize=9, color="#1f77b4")
    for x_value, y_value in zip(k_values, mean_nonzero):
        ax.text(x_value, max(y_value - 0.07, 0.02), f"{y_value:.2f}", ha="center", fontsize=9, color="#ff7f0e")
    ax.set_title("RFEM Sparsity as K Increases", fontweight="bold")
    ax.set_xlabel("K")
    ax.set_ylabel("Mean rate")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    save_pdf(fig, fig_dir / "rfem_sparsity_by_k.pdf")

    # Head sparsity heatmap.
    if per_head_rows:
        rfem_matrix_metrics = [
            "CLS self",
            "Special",
            "Content",
            "Content survive",
            "Row nonzero",
            "Full kept",
        ]
        rfem_value_matrix = []
        rfem_rows = [row for row in example_rows if row["method"] == "rfem"]
        for k in k_values:
            subset = [row for row in rfem_rows if float(row["k"]) == k]
            head_subset = [row for row in per_head_rows if float(row["k"]) == k]
            rfem_value_matrix.append(
                [
                    float(np.mean([float(row["cls_self_share"]) for row in subset])) if subset else 0.0,
                    float(np.mean([float(row["special_share"]) for row in subset])) if subset else 0.0,
                    float(np.mean([float(row["content_share"]) for row in subset])) if subset else 0.0,
                    float(np.mean([float(row["content_survival_rate"]) for row in subset])) if subset else 0.0,
                    float(np.mean([float(row["row_nonzero_rate"]) for row in subset])) if subset else 0.0,
                    float(np.mean([float(row["full_kept_pct"]) for row in head_subset])) / 100.0
                    if head_subset
                    else 0.0,
                ]
            )
        save_annotated_value_matrix(
            fig_dir=fig_dir,
            filename="rfem_k_value_matrix.pdf",
            matrix=np.asarray(rfem_value_matrix, dtype=float),
            row_labels=[f"K={k:g}" for k in k_values],
            col_labels=rfem_matrix_metrics,
            title="RFEM Mean Values by K",
            cbar_label="Mean value",
            value_fmt="{:.3f}",
            cmap="PuBuGn",
        )

        heads = list(range(1, 13))
        matrix = np.zeros((len(k_values), len(heads)), dtype=float)
        for row_idx, k in enumerate(k_values):
            for head in heads:
                vals = [
                    float(row["full_kept_pct"])
                    for row in per_head_rows
                    if float(row["k"]) == k and int(row["head"]) == head
                ]
                matrix[row_idx, head - 1] = float(np.mean(vals)) if vals else 0.0
        fig, ax = plt.subplots(figsize=(15, 6))
        im = ax.imshow(matrix, aspect="auto", cmap="magma")
        ax.set_title("Mean RFEM Full-Matrix Entries Kept per Head", fontweight="bold")
        ax.set_xlabel("Head")
        ax.set_ylabel("K")
        ax.set_xticks(np.arange(len(heads)))
        ax.set_xticklabels([f"H{head}" for head in heads])
        ax.set_yticks(np.arange(len(k_values)))
        ax.set_yticklabels([f"{k:g}" for k in k_values])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("% entries kept")
        fig.tight_layout()
        save_pdf(fig, fig_dir / "head_sparsity_heatmap.pdf")

    # Entropy.
    fig, ax = plt.subplots(figsize=(14, 7))
    data = [values_for(example_rows, method, k_value, "normalized_entropy") for method, k_value, _ in groups]
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_title("CLS-Row Concentration by Method", fontweight="bold")
    ax.set_ylabel("Normalized entropy")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=35)
    annotate_boxplot_means(ax, data)
    fig.tight_layout()
    save_pdf(fig, fig_dir / "entropy_by_method.pdf")

    if faithfulness_rows:
        groups_f = ordered_method_groups(faithfulness_rows)
        labels_f = [label for _, _, label in groups_f]
        means_f = []
        for method, k_value, _ in groups_f:
            vals = values_for(faithfulness_rows, method, k_value, "original_pred_prob_drop")
            means_f.append(float(np.mean(vals)) if vals else 0.0)
        fig, ax = plt.subplots(figsize=(14, 7))
        bars = ax.bar(labels_f, means_f, color="#9467bd")
        ax.set_title("Optional Faithfulness: Confidence Drop After Masking Top Content Tokens", fontweight="bold")
        ax.set_ylabel("Mean drop in original predicted-class probability")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", rotation=35)
        for bar, value in zip(bars, means_f):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
        fig.tight_layout()
        save_pdf(fig, fig_dir / "faithfulness_drop_by_method.pdf")


def make_diagnostic_figures(
    run_dir: Path,
    diagnostic_stage_rows: list[dict[str, Any]],
    histogram_rows: list[dict[str, Any]],
    histogram_values: list[float],
    diagnostic_k: float,
) -> None:
    fig_dir = run_dir / "figures"

    if diagnostic_stage_rows:
        stage_names = ["raw_L1H1", "AplusI_L1H1", "Anorm_L1H1"]
        stage_labels = ["Raw L1H1", "A+I L1H1", "A_norm L1H1"]
        stage_metrics = [
            ("cls_self_share", "CLS self"),
            ("special_share", "Special"),
            ("content_share", "Content"),
            ("normalized_entropy", "Entropy"),
            ("row_total_mass", "Row mass"),
            ("matrix_mean", "Matrix mean"),
            ("matrix_std", "Matrix std"),
        ]
        matrix = []
        for stage_name in stage_names:
            subset = [
                row for row in diagnostic_stage_rows if row["diagnostic_matrix"] == stage_name
            ]
            matrix.append(
                [
                    float(np.mean([float(row[metric]) for row in subset])) if subset else 0.0
                    for metric, _ in stage_metrics
                ]
            )
        save_annotated_value_matrix(
            fig_dir=fig_dir,
            filename="diagnostic_stage_value_matrix.pdf",
            matrix=np.asarray(matrix, dtype=float),
            row_labels=stage_labels,
            col_labels=[label for _, label in stage_metrics],
            title="Mean Diagnostic Construction-Stage Values",
            cbar_label="Mean value",
            value_fmt="{:.3f}",
            cmap="BuPu",
            vmin=0.0,
            vmax=max(1.0, float(np.asarray(matrix).max()) if matrix else 1.0),
        )

    if histogram_rows:
        k_values = sorted({float(row["k"]) for row in histogram_rows})
        threshold_means = []
        full_kept = []
        non_special_kept = []
        for k_value in k_values:
            subset = [row for row in histogram_rows if float(row["k"]) == k_value]
            threshold_means.append(float(np.mean([float(row["threshold"]) for row in subset])))
            full_kept.append(float(np.mean([float(row["full_ge_threshold_pct"]) for row in subset])))
            non_special_kept.append(float(np.mean([float(row["non_special_ge_threshold_pct"]) for row in subset])))

        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(k_values, threshold_means, marker="o", linewidth=2.5, color="#d62728", label="Mean threshold")
        ax1.set_xlabel("K")
        ax1.set_ylabel("Mean threshold", color="#d62728")
        ax1.tick_params(axis="y", labelcolor="#d62728")
        ax1.grid(True, linestyle="--", alpha=0.3)
        for x_value, y_value in zip(k_values, threshold_means):
            ax1.text(x_value, y_value, f"{y_value:.3f}", ha="center", va="bottom", fontsize=9)

        ax2 = ax1.twinx()
        ax2.plot(k_values, full_kept, marker="s", linewidth=2.2, color="#1f77b4", label="Full matrix >= threshold")
        ax2.plot(k_values, non_special_kept, marker="^", linewidth=2.2, color="#2ca02c", label="Non-special >= threshold")
        ax2.set_ylabel("% values above threshold")
        ax2.set_ylim(0, max(100.0, max(full_kept + non_special_kept) * 1.1))
        for x_value, y_value in zip(k_values, non_special_kept):
            ax2.text(x_value, y_value, f"{y_value:.1f}%", ha="center", va="bottom", fontsize=9, color="#2ca02c")

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")
        ax1.set_title("Diagnostic Histogram Threshold Summary", fontweight="bold")
        fig.tight_layout()
        save_pdf(fig, fig_dir / "diagnostic_histogram_threshold_summary.pdf")

    if histogram_values:
        subset = [
            row for row in histogram_rows if abs(float(row["k"]) - float(diagnostic_k)) < 1e-9
        ]
        if subset:
            mean_mu = float(np.mean([float(row["full_mu"]) for row in subset]))
            mean_threshold = float(np.mean([float(row["threshold"]) for row in subset]))
            save_histogram_pdf(
                fig_dir / f"diagnostic_histogram_values_K{diagnostic_k:g}.pdf",
                np.asarray(histogram_values, dtype=float),
                mean_mu,
                mean_threshold,
                diagnostic_k,
                "Aggregate Debug-Head Rollout Histogram\n[CLS]/[SEP]/[PAD] excluded from histogram bars only",
            )


def make_aopc_figures(run_dir: Path, aopc_rows: list[dict[str, Any]]) -> None:
    if not aopc_rows:
        return
    fig_dir = run_dir / "figures"
    groups = ordered_method_groups(aopc_rows)
    labels = [label for _, _, label in groups]

    # Bar chart: AOPC comp and suff side by side
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, metric, title, note, color in [
        (axes[0], "aopc_comp", "AOPC Comprehensiveness", "Higher = top tokens are more necessary", "#d62728"),
        (axes[1], "aopc_suff", "AOPC Sufficiency", "Higher = top tokens alone are sufficient", "#2ca02c"),
    ]:
        means = []
        for method, k_value, _ in groups:
            vals = values_for(aopc_rows, method, k_value, metric)
            means.append(float(np.mean(vals)) if vals else 0.0)
        bars = ax.bar(labels, means, color=color)
        ax.set_title(f"{title}\n({note})", fontweight="bold")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", rotation=35)
        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.01,
                f"{value:.3f}",
                ha="center",
                fontsize=9,
            )
    fig.suptitle("AOPC Faithfulness by Method", fontsize=18, fontweight="bold")
    fig.tight_layout()
    save_pdf(fig, fig_dir / "aopc_by_method.pdf")

    # Value matrix: comp + suff for all methods
    matrix_data = np.asarray(
        [
            [
                float(np.mean(values_for(aopc_rows, method, k_value, "aopc_comp")))
                if values_for(aopc_rows, method, k_value, "aopc_comp")
                else 0.0,
                float(np.mean(values_for(aopc_rows, method, k_value, "aopc_suff")))
                if values_for(aopc_rows, method, k_value, "aopc_suff")
                else 0.0,
            ]
            for method, k_value, _ in groups
        ],
        dtype=float,
    )
    save_annotated_value_matrix(
        fig_dir=fig_dir,
        filename="aopc_value_matrix.pdf",
        matrix=matrix_data,
        row_labels=labels,
        col_labels=["AOPC Comp", "AOPC Suff"],
        title="AOPC Faithfulness Metrics by Method",
        cbar_label="Mean value",
        value_fmt="{:.3f}",
        cmap="YlOrRd",
    )


def top_token_category_rows(example_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for method, k_value, label in ordered_method_groups(example_rows):
        subset = [
            row
            for row in example_rows
            if row["method"] == method and str(row.get("k", "")) == str(k_value)
        ]
        counts = Counter(row["top_category"] for row in subset)
        for category in ["special", "punct", "content"]:
            count = counts.get(category, 0)
            output.append(
                {
                    "method": method,
                    "k": k_value,
                    "method_label": label,
                    "top_category": category,
                    "count": count,
                    "pct": count / len(subset) * 100.0 if subset else 0.0,
                }
            )
    return output


def rfem_k_summary_rows(example_rows: list[dict[str, Any]], per_head_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    rfem = [row for row in example_rows if row["method"] == "rfem"]
    for k in sorted({float(row["k"]) for row in rfem}):
        subset = [row for row in rfem if float(row["k"]) == k]
        heads = [row for row in per_head_rows if float(row["k"]) == k]
        rows.append(
            {
                "k": k,
                "n_examples": len(subset),
                "mean_cls_self_share": float(np.mean([float(row["cls_self_share"]) for row in subset])),
                "mean_special_share": float(np.mean([float(row["special_share"]) for row in subset])),
                "mean_content_share": float(np.mean([float(row["content_share"]) for row in subset])),
                "mean_content_survival_rate": float(np.mean([float(row["content_survival_rate"]) for row in subset])),
                "top_special_rate": float(np.mean([float(row["top_is_special"]) for row in subset])),
                "mean_row_nonzero_rate": float(np.mean([float(row["row_nonzero_rate"]) for row in subset])),
                "mean_full_matrix_kept_pct": float(np.mean([float(row["full_kept_pct"]) for row in heads]))
                if heads
                else 0.0,
                "mean_head_weight": float(np.mean([float(row["weight"]) for row in heads])) if heads else 0.0,
            }
        )
    return rows


def high_sink_example_rows(example_rows: list[dict[str, Any]], top_n: int = 25) -> list[dict[str, Any]]:
    selected = []
    for method, k_value, label in ordered_method_groups(example_rows):
        subset = [
            row
            for row in example_rows
            if row["method"] == method and str(row.get("k", "")) == str(k_value)
        ]
        subset_sorted = sorted(
            subset,
            key=lambda row: (float(row["special_share"]), float(row["cls_self_share"])),
            reverse=True,
        )
        for rank, row in enumerate(subset_sorted[:top_n], start=1):
            selected.append(
                {
                    "rank_within_method": rank,
                    "method_label": label,
                    "method": method,
                    "k": k_value,
                    "example_id": row["example_id"],
                    "label": row["label"],
                    "prediction": row["prediction"],
                    "correct": row["correct"],
                    "special_share": row["special_share"],
                    "cls_self_share": row["cls_self_share"],
                    "content_share": row["content_share"],
                    "top_token": row["top_token"],
                    "top_category": row["top_category"],
                    "sentence": row["sentence"],
                    "tokens": row["tokens"],
                }
            )
    return selected


def format_float(value: Any, places: int = 4) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value):.{places}f}"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(out)


def build_report(
    args: argparse.Namespace,
    run_dir: Path,
    examples: list[dict[str, Any]],
    example_rows: list[dict[str, Any]],
    method_summary: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    rfem_k_rows: list[dict[str, Any]],
    accuracy: float | None,
    elapsed_sec: float,
    aopc_summary: list[dict[str, Any]] | None = None,
) -> str:
    lines = []
    lines.append("# Quantitative Sink Analysis Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("")
    lines.append(
        "Evaluate SST-2 to quantitatively validate the qualitative finding that "
        "CLS/special-token sink behavior is consistent at dataset scale."
    )
    lines.append("")
    lines.append("## Run Configuration")
    lines.append("")
    config_rows = [
        ["Model", args.model_name],
        ["Split", args.split_name or (args.split_file.stem if args.split_file is not None else args.split)],
        ["Split file", "" if args.split_file is None else str(args.split_file)],
        ["Examples evaluated", len(examples)],
        ["K values", ", ".join(f"{k:g}" for k in args.k_values)],
        ["Diagnostic layer/head", f"L{args.diagnostic_layer} H{args.diagnostic_head}"],
        ["Diagnostic K", f"{args.diagnostic_k:g}"],
        ["Diagnostic example PDF sets", args.diagnostic_pdf_examples],
        ["Max length", args.max_length],
        ["Faithfulness enabled", str(bool(args.faithfulness))],
        ["Output folder", str(run_dir)],
        ["Elapsed seconds", f"{elapsed_sec:.1f}"],
    ]
    if accuracy is not None:
        config_rows.append(["Model accuracy on evaluated labeled examples", f"{accuracy * 100:.2f}%"])
    lines.append(markdown_table(["Setting", "Value"], config_rows))
    lines.append("")

    lines.append("## Main Sink Metrics")
    lines.append("")
    table_rows = []
    summary_by_label = {
        (row.get("method"), str(row.get("k", ""))): row for row in method_summary
    }
    for method, k_value, label in ordered_method_groups(example_rows):
        row = summary_by_label[(method, str(k_value))]
        table_rows.append(
            [
                label,
                row["n"],
                format_float(row.get("cls_self_share_mean")),
                format_float(row.get("special_share_mean")),
                format_float(row.get("content_share_mean")),
                format_float(row.get("content_survival_rate_mean")),
                format_float(row.get("top_is_special_mean")),
                format_float(row.get("normalized_entropy_mean")),
            ]
        )
    lines.append(
        markdown_table(
            [
                "Method",
                "N",
                "Mean CLS Self Share",
                "Mean Special Share",
                "Mean Content Share",
                "Mean Content Survival",
                "Top Special Rate",
                "Mean Norm. Entropy",
            ],
            table_rows,
        )
    )
    lines.append("")

    lines.append("## RFEM by K")
    lines.append("")
    lines.append(
        markdown_table(
            [
                "K",
                "Mean CLS Self Share",
                "Mean Special Share",
                "Mean Content Share",
                "Mean Content Survival",
                "Top Special Rate",
                "Mean Full Matrix Kept %",
            ],
            [
                [
                    f"{row['k']:g}",
                    format_float(row["mean_cls_self_share"]),
                    format_float(row["mean_special_share"]),
                    format_float(row["mean_content_share"]),
                    format_float(row["mean_content_survival_rate"]),
                    format_float(row["top_special_rate"]),
                    format_float(row["mean_full_matrix_kept_pct"], 2),
                ]
                for row in rfem_k_rows
            ],
        )
    )
    lines.append("")

    lines.append("## Top Token Categories")
    lines.append("")
    category_table = []
    for row in category_rows:
        category_table.append(
            [
                row["method_label"],
                row["top_category"],
                row["count"],
                format_float(row["pct"], 2) + "%",
            ]
        )
    lines.append(markdown_table(["Method", "Top Category", "Count", "Percent"], category_table))
    lines.append("")

    if aopc_summary:
        lines.append("## AOPC Faithfulness Metrics (ERASER Standard)")
        lines.append("")
        lines.append(
            "Comprehensiveness: mean confidence drop when top-k% content tokens are masked. "
            "Higher = those tokens are more necessary for the prediction. "
            "Sufficiency: mean confidence when only top-k% content tokens are retained. "
            "Higher = top tokens alone are sufficient to reproduce the prediction. "
            f"K fractions used: {', '.join(f'{f:.0%}' for f in args.aopc_k_fractions)}."
        )
        lines.append("")
        aopc_by_method = {
            (row.get("method"), str(row.get("k", ""))): row for row in aopc_summary
        }
        aopc_table = []
        for method, k_value, label in ordered_method_groups(example_rows):
            row = aopc_by_method.get((method, str(k_value)))
            if row:
                aopc_table.append([
                    label,
                    row.get("n", ""),
                    format_float(row.get("aopc_comp_mean")),
                    format_float(row.get("aopc_suff_mean")),
                ])
        lines.append(
            markdown_table(
                ["Method", "N", "AOPC Comp (↑ better)", "AOPC Suff (↑ better)"],
                aopc_table,
            )
        )
        lines.append("")

    lines.append("## Files to Use in the Report")
    lines.append("")
    lines.extend(
        [
            "- `quantitative_sink_report.md`: this summary.",
            "- `method_summary.csv`: aggregate table by method.",
            "- `rfem_k_summary.csv`: RFEM K-specific table.",
            "- `top_token_categories.csv`: top-token category counts.",
            "- `high_sink_examples.csv`: examples with strongest special-token sink.",
            "- `diagnostic_stage_metrics.csv`: per-example raw L1H1, A+I, and A_norm metrics.",
            "- `diagnostic_stage_summary.csv`: aggregate diagnostic construction-stage metrics.",
            "- `histogram_diagnostics.csv`: per-example histogram/threshold metrics.",
            "- `histogram_diagnostics_summary.csv`: aggregate histogram/threshold summary.",
            "- `figures/method_metric_value_matrix.pdf`",
            "- `figures/rfem_k_value_matrix.pdf`",
            "- `figures/top_token_category_value_matrix.pdf`",
            "- `figures/diagnostic_stage_value_matrix.pdf`",
            "- `figures/diagnostic_histogram_threshold_summary.pdf`",
            "- `figures/diagnostic_histogram_values_K*.pdf`",
            "- `diagnostic_examples/example_*/`: sampled per-sentence qualitative PDFs.",
            "- `figures/sink_share_by_method.pdf`",
            "- `figures/top_token_category_by_method.pdf`",
            "- `figures/content_survival_by_method.pdf`",
            "- `figures/rfem_sparsity_by_k.pdf`",
            "- `figures/head_sparsity_heatmap.pdf`",
            "- `figures/entropy_by_method.pdf`",
            "- `aopc_metrics.csv` (if --aopc): per-example AOPC comprehensiveness and sufficiency.",
            "- `aopc_summary.csv` (if --aopc): aggregate AOPC by method.",
            "- `figures/aopc_by_method.pdf` (if --aopc): bar chart of AOPC metrics.",
            "- `figures/aopc_value_matrix.pdf` (if --aopc): AOPC value matrix.",
        ]
    )
    lines.append("")
    lines.append("## Interpretation Guide")
    lines.append("")
    lines.append(
        "High `cls_self_share`, high `special_share`, or high `top_special_rate` "
        "means the method often concentrates explanation mass on special tokens. "
        "Low `content_survival_rate`, especially for larger K values, means RFEM "
        "filtering is leaving fewer real content tokens with nonzero CLS-row score."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    start = time.time()
    device = choose_device(args.device)
    run_dir = make_run_dir(args.output_root, args.run_name)

    config = vars(args).copy()
    config["data_dir"] = str(args.data_dir.resolve())
    config["split_file"] = "" if args.split_file is None else str(args.split_file.resolve())
    config["split_name_resolved"] = args.split_name or (
        args.split_file.stem if args.split_file is not None else args.split
    )
    config["output_root"] = str(args.output_root.resolve())
    config["run_dir"] = str(run_dir.resolve())
    config["device_resolved"] = str(device)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    examples = load_sst2_split(
        data_dir=args.data_dir,
        split=args.split,
        max_examples=args.max_examples,
        split_file=args.split_file,
        split_name=args.split_name,
    )
    if not examples:
        raise RuntimeError("No SST-2 examples were loaded.")

    print(f"Loading tokenizer/model: {args.model_name}")
    tokenizer = BertTokenizer.from_pretrained(args.model_name)
    model = load_model_with_attentions(args.model_name)
    model.to(device)
    model.eval()
    print(f"Device: {device}")
    split_display = args.split_name or (args.split_file.stem if args.split_file is not None else args.split)
    print(f"Examples: {len(examples)} from split={split_display}")
    if not args.no_progress_bar:
        print("Progress:")

    diagnostic_layer_idx = args.diagnostic_layer - 1
    diagnostic_head_idx = args.diagnostic_head - 1
    if diagnostic_layer_idx < 0 or diagnostic_head_idx < 0:
        raise ValueError("--diagnostic-layer and --diagnostic-head are 1-based and must be >= 1.")
    diagnostic_k = min(args.k_values, key=lambda value: abs(float(value) - float(args.diagnostic_k)))
    if abs(float(diagnostic_k) - float(args.diagnostic_k)) > 1e-9:
        print(
            f"Requested diagnostic K={args.diagnostic_k:g} is not in --k-values; "
            f"using nearest available K={diagnostic_k:g}."
        )

    example_rows: list[dict[str, Any]] = []
    per_head_rows: list[dict[str, Any]] = []
    diagnostic_stage_rows: list[dict[str, Any]] = []
    histogram_rows: list[dict[str, Any]] = []
    histogram_values_for_plot: list[float] = []
    diagnostic_example_payloads: list[dict[str, Any]] = []
    faithfulness_rows: list[dict[str, Any]] = []
    aopc_rows: list[dict[str, Any]] = []
    correct_values: list[int] = []
    aopc_max = (
        len(examples)
        if (not args.aopc or args.aopc_max_examples == 0)
        else min(args.aopc_max_examples, len(examples))
    )
    if args.aopc:
        print(
            f"AOPC enabled: fractions={args.aopc_k_fractions}, "
            f"max_examples={aopc_max} "
            f"(~{aopc_max * len(args.k_values + [None, None]) * len(args.aopc_k_fractions) * 2} extra forward passes)"
        )
    progress_started_at = time.time()

    for idx, item in enumerate(examples, start=1):
        tokens, inputs, attn_all, _logits, probs = model_forward_with_attentions(
            model=model,
            tokenizer=tokenizer,
            text=item["sentence"],
            device=device,
            max_length=args.max_length,
        )
        pred = int(probs.argmax().item())
        if item.get("label") is not None:
            correct_values.append(int(pred == int(item["label"])))

        layers, heads, _, _ = attn_all.shape
        if diagnostic_layer_idx >= layers:
            raise ValueError(f"--diagnostic-layer={args.diagnostic_layer} but model has {layers} layers.")
        if diagnostic_head_idx >= heads:
            raise ValueError(f"--diagnostic-head={args.diagnostic_head} but model has {heads} heads.")

        last_layer_mean = attn_all[-1].mean(dim=0)
        rollout = attention_rollout(attn_all)
        head_rollouts = rfem_per_head_rollout(attn_all)
        raw_diag, plus_i_diag, norm_diag = diagnostic_stage_matrices(
            attn_all,
            diagnostic_layer_idx,
            diagnostic_head_idx,
        )
        diagnostic_stage_rows.extend(
            build_diagnostic_stage_rows(
                item=item,
                tokens=tokens,
                pred=pred,
                probs=probs,
                matrices={
                    "raw_L1H1": raw_diag,
                    "AplusI_L1H1": plus_i_diag,
                    "Anorm_L1H1": norm_diag,
                },
                layer_number=args.diagnostic_layer,
                head_number=args.diagnostic_head,
            )
        )
        histogram_rows.extend(
            build_histogram_diagnostic_rows(
                item=item,
                tokens=tokens,
                head_rollouts=head_rollouts,
                head_idx=diagnostic_head_idx,
                k_values=[float(k) for k in args.k_values],
            )
        )
        histogram_values_for_plot.extend(
            float(value)
            for value in non_special_matrix_values(head_rollouts[diagnostic_head_idx], tokens)
        )

        method_rows_this_example = []
        vanilla_row = build_method_row(item, tokens, pred, probs, "vanilla", None, last_layer_mean[0])
        rollout_row = build_method_row(item, tokens, pred, probs, "rollout", None, rollout[0])
        method_rows_this_example.extend([vanilla_row, rollout_row])

        rows_for_ranking: list[tuple[str, float | None, torch.Tensor]] = [
            ("vanilla", None, last_layer_mean[0]),
            ("rollout", None, rollout[0]),
        ]
        rfem_cls_by_k: dict[float, torch.Tensor] = {}
        diagnostic_hist_mu = 0.0
        diagnostic_hist_threshold = 0.0

        for k_value in args.k_values:
            head_masks, means, stds, thresholds = rfem_k_sigma_filter(head_rollouts, k_value)
            aggregate, weights = rfem_aggregate_heads_weighted(head_masks, head_rollouts)
            rfem_cls_by_k[float(k_value)] = aggregate[0].detach().cpu()
            if abs(float(k_value) - float(diagnostic_k)) < 1e-9:
                diagnostic_hist_mu = float(means[diagnostic_head_idx].detach().cpu().item())
                diagnostic_hist_threshold = float(thresholds[diagnostic_head_idx].detach().cpu().item())
            rfem_row = build_method_row(item, tokens, pred, probs, "rfem", k_value, aggregate[0])
            method_rows_this_example.append(rfem_row)
            per_head_rows.extend(
                build_per_head_rows(
                    item=item,
                    tokens=tokens,
                    k_value=k_value,
                    head_masks=head_masks,
                    head_rollouts=head_rollouts,
                    means=means,
                    stds=stds,
                    thresholds=thresholds,
                    weights=weights,
                )
            )
            rows_for_ranking.append(("rfem", k_value, aggregate[0]))

        example_rows.extend(method_rows_this_example)

        if args.aopc and idx <= aopc_max:
            aopc_method_rows: list[tuple[str, float | None, torch.Tensor]] = [
                ("vanilla", None, last_layer_mean[0].detach().cpu()),
                ("rollout", None, rollout[0].detach().cpu()),
            ]
            for k_value in args.k_values:
                aopc_method_rows.append(("rfem", k_value, rfem_cls_by_k[float(k_value)]))
            aopc_rows.extend(
                compute_example_aopc(
                    model=model,
                    tokenizer=tokenizer,
                    inputs=inputs,
                    tokens=tokens,
                    pred=pred,
                    probs=probs,
                    method_ranking_rows=aopc_method_rows,
                    k_fractions=args.aopc_k_fractions,
                    item=item,
                )
            )

        if len(diagnostic_example_payloads) < max(args.diagnostic_pdf_examples, 0):
            diagnostic_example_payloads.append(
                {
                    "example_id": item["example_id"],
                    "sentence": item["sentence"],
                    "tokens": tokens,
                    "raw_matrix": raw_diag.detach().cpu(),
                    "plus_i_matrix": plus_i_diag.detach().cpu(),
                    "norm_matrix": norm_diag.detach().cpu(),
                    "diagnostic_head_rollout": head_rollouts[diagnostic_head_idx].detach().cpu(),
                    "hist_mu": diagnostic_hist_mu,
                    "hist_threshold": diagnostic_hist_threshold,
                    "bar_rows": {
                        "Vanilla": last_layer_mean[0].detach().cpu(),
                        "Rollout": rollout[0].detach().cpu(),
                        f"RFEM K={diagnostic_k:g}": rfem_cls_by_k[float(diagnostic_k)],
                    },
                }
            )

        if args.faithfulness:
            for method, k_value, cls_row in rows_for_ranking:
                ranked = rank_content_indices(cls_row, tokens)
                selected = ranked[: max(args.mask_top_k, 0)]
                faith = masked_forward_drop(
                    model=model,
                    inputs=inputs,
                    positions_to_mask=selected,
                    original_pred=pred,
                    original_label=item.get("label"),
                    original_probs=probs,
                    tokenizer=tokenizer,
                )
                faithfulness_rows.append(
                    add_common_fields(
                        {
                            "method": method,
                            "k": "" if k_value is None else k_value,
                            "mask_top_k": args.mask_top_k,
                            "masked_positions": " ".join(str(p) for p in selected),
                            "masked_tokens": " ".join(tokens[p] for p in selected),
                            **faith,
                        },
                        item,
                        tokens,
                        pred,
                        probs,
                    )
                )

        if not args.no_progress_bar:
            render_progress_bar(idx, len(examples), progress_started_at)
        elif args.progress_every > 0 and (idx % args.progress_every == 0 or idx == len(examples)):
            print(f"Processed {idx}/{len(examples)} examples")

    metrics = [
        "row_total_mass",
        "cls_self_share",
        "special_share",
        "content_share",
        "punct_share",
        "content_survival_rate",
        "row_nonzero_rate",
        "top_is_special",
        "top_is_content",
        "special_to_content_top_ratio",
        "normalized_entropy",
        "effective_tokens",
    ]
    method_summary = summarize_rows(example_rows, ["method", "k"], metrics)
    method_summary_by_label = summarize_rows(example_rows, ["label", "method", "k"], metrics)
    category_rows = top_token_category_rows(example_rows)
    rfem_k_rows = rfem_k_summary_rows(example_rows, per_head_rows)
    high_sink_rows = high_sink_example_rows(example_rows, top_n=25)
    per_head_summary = summarize_rows(
        per_head_rows,
        ["k", "head"],
        [
            "full_kept_pct",
            "cls_row_kept_pct",
            "cls_content_kept_rate",
            "cls_special_kept_rate",
            "threshold",
            "weight",
        ],
    )
    diagnostic_stage_summary = summarize_rows(
        diagnostic_stage_rows,
        ["diagnostic_matrix", "layer", "head"],
        [
            "matrix_mean",
            "matrix_std",
            "matrix_min",
            "matrix_max",
            "row_total_mass",
            "cls_self_share",
            "special_share",
            "content_share",
            "normalized_entropy",
        ],
    )
    histogram_summary = summarize_rows(
        histogram_rows,
        ["k", "head"],
        [
            "full_mu",
            "full_sigma",
            "threshold",
            "full_ge_threshold_pct",
            "non_special_mean",
            "non_special_std",
            "non_special_ge_threshold_pct",
        ],
    )

    write_csv(run_dir / "example_metrics.csv", example_rows)
    write_csv(run_dir / "per_head_metrics.csv", per_head_rows)
    write_csv(run_dir / "per_head_summary.csv", per_head_summary)
    write_csv(run_dir / "diagnostic_stage_metrics.csv", diagnostic_stage_rows)
    write_csv(run_dir / "diagnostic_stage_summary.csv", diagnostic_stage_summary)
    write_csv(run_dir / "histogram_diagnostics.csv", histogram_rows)
    write_csv(run_dir / "histogram_diagnostics_summary.csv", histogram_summary)
    write_csv(run_dir / "method_summary.csv", method_summary)
    write_csv(run_dir / "method_summary_by_label.csv", method_summary_by_label)
    write_csv(run_dir / "top_token_categories.csv", category_rows)
    write_csv(run_dir / "rfem_k_summary.csv", rfem_k_rows)
    write_csv(run_dir / "high_sink_examples.csv", high_sink_rows)

    aopc_summary: list[dict[str, Any]] = []
    if args.aopc and aopc_rows:
        aopc_summary = summarize_rows(
            aopc_rows,
            ["method", "k"],
            ["aopc_comp", "aopc_suff", "original_prob"],
        )
        write_csv(run_dir / "aopc_metrics.csv", aopc_rows)
        write_csv(run_dir / "aopc_summary.csv", aopc_summary)
        print(f"AOPC computed on {aopc_max} examples.")

    faithfulness_summary = []
    if args.faithfulness:
        faithfulness_summary = summarize_rows(
            faithfulness_rows,
            ["method", "k"],
            ["original_pred_prob_drop", "gold_prob_drop"],
        )
        write_csv(run_dir / "faithfulness_metrics.csv", faithfulness_rows)
        write_csv(run_dir / "faithfulness_summary.csv", faithfulness_summary)

    if not args.no_figures:
        make_figures(
            run_dir=run_dir,
            example_rows=example_rows,
            per_head_rows=per_head_rows,
            faithfulness_rows=faithfulness_rows if args.faithfulness else None,
        )
        if args.aopc and aopc_rows:
            make_aopc_figures(run_dir=run_dir, aopc_rows=aopc_rows)
        make_diagnostic_figures(
            run_dir=run_dir,
            diagnostic_stage_rows=diagnostic_stage_rows,
            histogram_rows=histogram_rows,
            histogram_values=histogram_values_for_plot,
            diagnostic_k=float(diagnostic_k),
        )
        for payload in diagnostic_example_payloads:
            save_diagnostic_example_pdfs(
                run_dir=run_dir,
                payload=payload,
                diagnostic_k=float(diagnostic_k),
            )

    accuracy = float(np.mean(correct_values)) if correct_values else None
    elapsed = time.time() - start
    report = build_report(
        args=args,
        run_dir=run_dir,
        examples=examples,
        example_rows=example_rows,
        method_summary=method_summary,
        category_rows=category_rows,
        rfem_k_rows=rfem_k_rows,
        accuracy=accuracy,
        elapsed_sec=elapsed,
        aopc_summary=aopc_summary if args.aopc else None,
    )
    (run_dir / "quantitative_sink_report.md").write_text(report, encoding="utf-8")

    print(f"\nDone. Outputs written to:\n  {run_dir}")
    print(f"Start with:\n  {run_dir / 'quantitative_sink_report.md'}")


if __name__ == "__main__":
    main()
