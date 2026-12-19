"""Shared RFEM core reproducing the literal TRDP1 baseline (SPEC_LOCK.md, baseline_mode = literal_trdp1).

Every numeric step mirrors the authoritative TRDP1 scripts operation by operation (per-head loops, the same
reduction calls, the same clamp, the same multiplication order) so results are bit-identical on CPU float32.
No sink-aware, gradient-weighted, SHAP or other attribution logic lives here.

Entry point: ``compute_rfem(attentions, adapter=..., filter_behavior=..., k_values=..., eos_pos=...)``.
``adapter`` and ``filter_behavior`` are keyword-only with no defaults, and ``filter_behavior`` must equal the
behavior locked for that adapter; there is no implicit modality default anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

BASELINE_MODE = "literal_trdp1"
K_VALUES = (0.0, 0.3, 0.5, 1.0)

FILTER_BEHAVIORS = ("binary_indicator", "value_preserving", "value_preserving_causal")
STATS_REGIONS = ("full_matrix", "causal_lower_triangle_including_diagonal")

# Locked per-adapter behavior (mirrors SPEC_LOCK.json["adapters"]; a test enforces equality).
ADAPTERS = {
    "bert": {
        "filter_behavior": "binary_indicator",
        "stats_region": "full_matrix",
        "readout": "cls_row",
        "layers": 12, "heads": 12,
        "standard_rollout_clamp": False,  # rfem_pipeline.py:360 has no clamp
        "trdp1_script": "rfem_pipeline.py",
    },
    "clip_text": {
        "filter_behavior": "value_preserving_causal",
        "stats_region": "causal_lower_triangle_including_diagonal",
        "readout": "eos_row",
        "layers": 12, "heads": 8,
        "standard_rollout_clamp": True,   # rfem_clip_pipeline.py:455
        "trdp1_script": "rfem_clip_pipeline.py",
    },
    "clip_vision": {
        "filter_behavior": "value_preserving",
        "stats_region": "full_matrix",
        "readout": "cls_to_patches",
        "layers": 12, "heads": 12,
        "standard_rollout_clamp": True,   # rfem_clip_vision_pipeline.py:585
        "trdp1_script": "rfem_clip_vision_pipeline.py",
        "tokens": 50, "grid": 7,
    },
}

ROW_SUM_CLAMP = 1e-9

# Named, non-primary sensitivity variants (SPEC_AMENDMENT_01.md). They reuse the primary rollout and weights and
# change only the filter; they never replace the literal_trdp1 result and must be requested by name.
SENSITIVITY_VARIANTS = {
    "bert_value_preserving": {
        "adapter": "bert",
        "filter_behavior": "value_preserving",
        "stats_region": "full_matrix",
        "status": "sensitivity analysis approved by the author on 2026-10-03; not literal_trdp1",
        "rationale": "TRDP1 docstring/context.md describe a value-preserving BERT filter; the executable code binarizes",
    },
}


# ── input handling ──────────────────────────────────────────────────────────
def as_layer_list(attentions: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Accept the HF tuple of (1, H, T, T) tensors (or (H, T, T)) in layer order; return (H, T, T) views.

    Uses ``squeeze(0)`` like TRDP1 so the per-head slices are the same tensor views TRDP1 multiplies.
    """
    layers = []
    for index, layer in enumerate(attentions):
        if layer.dim() == 4:
            if layer.shape[0] != 1:
                raise ValueError(f"layer {index}: batch size must be 1, got {tuple(layer.shape)}")
            layer = layer.squeeze(0)
        if layer.dim() != 3 or layer.shape[-1] != layer.shape[-2]:
            raise ValueError(f"layer {index}: expected (H, T, T), got {tuple(layer.shape)}")
        layers.append(layer)
    if not layers:
        raise ValueError("no attention layers")
    shape = layers[0].shape
    if any(layer.shape != shape for layer in layers):
        raise ValueError("all layers must share (H, T, T)")
    return layers


def check_adapter(adapter: str, filter_behavior: str) -> dict:
    if adapter not in ADAPTERS:
        raise ValueError(f"unknown adapter {adapter!r}; expected one of {sorted(ADAPTERS)}")
    if filter_behavior not in FILTER_BEHAVIORS:
        raise ValueError(f"unknown filter_behavior {filter_behavior!r}; expected one of {FILTER_BEHAVIORS}")
    locked = ADAPTERS[adapter]["filter_behavior"]
    if filter_behavior != locked:
        raise ValueError(f"adapter {adapter!r} is locked to filter_behavior={locked!r} under {BASELINE_MODE}; "
                         f"got {filter_behavior!r}")
    return ADAPTERS[adapter]


# ── step 1: residual + row normalization, rollouts ──────────────────────────
def residual_row_normalize(attention: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
    """N = (A + I) / rowsum(A + I), row sum clamped at 1e-9 when ``clamp`` (TRDP1 per-head rollout)."""
    T = attention.shape[-1]
    eye = torch.eye(T, device=attention.device, dtype=attention.dtype)
    plus_i = attention + eye
    row_sum = plus_i.sum(dim=-1, keepdim=True)
    if clamp:
        row_sum = row_sum.clamp(min=ROW_SUM_CLAMP)
    return plus_i / row_sum


def per_head_rollout(attentions: Sequence[torch.Tensor], *, return_layer_norms: bool = False):
    """A_hat_h = N_h^(L) ... N_h^(1): M_0 = I, M_l = N_h^(l) @ M_{l-1} (newest layer on the left).

    Literal TRDP1 loop (heads outer, layers inner) with the same view slicing and clamp.
    Returns head_rollouts (H, T, T) and, optionally, all normalized layer matrices (L, H, T, T).
    """
    layers = as_layer_list(attentions)
    H, T, _ = layers[0].shape
    device, dtype = layers[0].device, layers[0].dtype
    eye = torch.eye(T, device=device, dtype=dtype)
    rollouts, norms = [], []
    for h in range(H):
        mat = torch.eye(T, device=device, dtype=dtype)
        head_norms = []
        for layer in layers:
            a_plus_i = layer[h] + eye
            a_norm = a_plus_i / a_plus_i.sum(dim=-1, keepdim=True).clamp(min=ROW_SUM_CLAMP)
            mat = a_norm @ mat
            if return_layer_norms:
                head_norms.append(a_norm)
        rollouts.append(mat)
        if return_layer_norms:
            norms.append(torch.stack(head_norms, dim=0))
    head_rollouts = torch.stack(rollouts, dim=0)
    if return_layer_norms:
        return head_rollouts, torch.stack(norms, dim=1)  # (L, H, T, T)
    return head_rollouts


def standard_rollout(attentions: Sequence[torch.Tensor], *, clamp: bool) -> torch.Tensor:
    """Diagnostic Abnar-Zuidema rollout: heads averaged per layer, +I, row-normalized, left-multiplied.

    ``clamp`` must be stated: BERT's TRDP1 rollout has no clamp, both CLIP rollouts clamp.
    """
    layers = as_layer_list(attentions)
    _, T, _ = layers[0].shape
    device, dtype = layers[0].device, layers[0].dtype
    rollout = torch.eye(T, device=device, dtype=dtype)
    for layer in layers:
        a = layer.mean(dim=0)
        a_plus_i = a + torch.eye(T, device=device, dtype=dtype)
        row_sum = a_plus_i.sum(dim=-1, keepdim=True)
        if clamp:
            row_sum = row_sum.clamp(min=ROW_SUM_CLAMP)
        rollout = (a_plus_i / row_sum) @ rollout
    return rollout


# ── step 2: K-sigma statistics and filters ──────────────────────────────────
def lower_triangle_mask(T: int, device=None) -> torch.Tensor:
    return torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))


def k_sigma_statistics(head_rollouts: torch.Tensor, *, k: float, stats_region: str):
    """Per-head mu, population sigma and threshold mu + k*sigma, computed per head exactly as TRDP1 does."""
    if stats_region not in STATS_REGIONS:
        raise ValueError(f"unknown stats_region {stats_region!r}")
    H, T, _ = head_rollouts.shape
    tril = lower_triangle_mask(T, head_rollouts.device) if stats_region != "full_matrix" else None
    means, stds, thresholds = [], [], []
    for h in range(H):
        values = head_rollouts[h] if tril is None else head_rollouts[h][tril]
        mu = values.mean()
        sigma = values.std(unbiased=False)
        means.append(mu)
        stds.append(sigma)
        thresholds.append(mu + k * sigma)
    return torch.stack(means), torch.stack(stds), torch.stack(thresholds)


def bidirectional_k_sigma_statistics(head_rollouts: torch.Tensor, *, k: float):
    return k_sigma_statistics(head_rollouts, k=k, stats_region="full_matrix")


def causal_k_sigma_statistics(head_rollouts: torch.Tensor, *, k: float):
    return k_sigma_statistics(head_rollouts, k=k, stats_region="causal_lower_triangle_including_diagonal")


def apply_filter(head_rollouts: torch.Tensor, thresholds: torch.Tensor, *, filter_behavior: str) -> torch.Tensor:
    """Per-head filter with survival rule A_hat >= tau (TRDP1 torch.where calls, head by head)."""
    H, T, _ = head_rollouts.shape
    tril = lower_triangle_mask(T, head_rollouts.device) if filter_behavior == "value_preserving_causal" else None
    out = []
    for h in range(H):
        r = head_rollouts[h]
        thr = thresholds[h]
        if filter_behavior == "binary_indicator":       # rfem_pipeline.py:424
            out.append(torch.where(r >= thr, torch.ones_like(r), torch.zeros_like(r)))
        elif filter_behavior == "value_preserving":     # rfem_clip_vision_pipeline.py:652
            out.append(torch.where(r >= thr, r, torch.zeros_like(r)))
        elif filter_behavior == "value_preserving_causal":  # rfem_clip_pipeline.py:529-533
            out.append(torch.where((r >= thr) & tril, r, torch.zeros_like(r)))
        else:
            raise ValueError(f"unknown filter_behavior {filter_behavior!r}")
    return torch.stack(out)


# ── step 3: weights and aggregation ─────────────────────────────────────────
def head_weights(head_rollouts: torch.Tensor) -> torch.Tensor:
    """w_h = max of the pre-filter rollout A_hat_h (K-independent)."""
    return torch.stack([head_rollouts[h].max() for h in range(head_rollouts.shape[0])])


def aggregate_heads(filtered: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """A_rfem = sum_h w_h * A_bar_h; no division by sum(w) or H."""
    H = filtered.shape[0]
    return (weights.view(H, 1, 1) * filtered).sum(dim=0)


# ── readouts ────────────────────────────────────────────────────────────────
def bert_cls_readout(aggregated: torch.Tensor) -> torch.Tensor:
    return aggregated[0]


def clip_text_eos_readout(aggregated: torch.Tensor, eos_pos: int) -> torch.Tensor:
    T = aggregated.shape[0]
    if eos_pos != T - 1:
        raise ValueError(f"CLIP text maps must be trimmed to eos_pos + 1 (got eos_pos={eos_pos}, T={T})")
    return aggregated[eos_pos]


def clip_vision_patch_readout(aggregated: torch.Tensor, grid: int = 7) -> torch.Tensor:
    """CLS row without the CLS-self column: exactly grid*grid patch values, patch p at (p // grid, p % grid)."""
    if aggregated.shape[0] != grid * grid + 1:
        raise ValueError(f"expected {grid * grid + 1} tokens, got {aggregated.shape[0]}")
    patches = aggregated[0, 1:]
    assert patches.numel() == grid * grid
    return patches


def patches_to_grid(patches, grid: int = 7) -> np.ndarray:
    values = patches.detach().cpu().numpy() if isinstance(patches, torch.Tensor) else np.asarray(patches)
    if values.size != grid * grid:
        raise ValueError(f"expected {grid * grid} patch values, got {values.size}")
    return values.reshape(grid, grid)  # row-major


def patch_coordinates(index: int, grid: int = 7) -> tuple[int, int]:
    return index // grid, index % grid


# ── ranking and diagnostics ─────────────────────────────────────────────────
def stable_rank(scores, indices: Sequence[int] | None = None) -> list[int]:
    """Indices ordered by descending score, ties broken by ascending original index (deterministic)."""
    values = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    values = values.astype(np.float64)
    if indices is None:
        indices = range(len(values))
    indices = [int(i) for i in indices]
    if any(not np.isfinite(values[i]) for i in indices):
        raise ValueError("non-finite score in ranking")
    return sorted(indices, key=lambda i: (-values[i], i))


def score_diagnostics(scores, unit_indices: Sequence[int] | None = None) -> dict:
    """Empty-map flag, non-zero fraction and exact-tie statistics over the ranked units."""
    values = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    values = values.astype(np.float64)
    if unit_indices is None:
        unit_indices = range(len(values))
    unit = values[list(unit_indices)]
    n = int(unit.size)
    nonzero = unit != 0.0
    uniques, counts = np.unique(unit, return_counts=True)
    tied_groups = [(u, c) for u, c in zip(uniques, counts) if c > 1]
    nonzero_tied = [(u, c) for u, c in tied_groups if u != 0.0]
    return {
        "n_units": n,
        "n_nonzero": int(nonzero.sum()),
        "nonzero_fraction": float(nonzero.mean()) if n else 0.0,
        "is_empty": bool(n == 0 or not nonzero.any()),
        "n_distinct_scores": int(uniques.size),
        "n_tie_groups": len(tied_groups),
        "n_tied_units": int(sum(c for _, c in tied_groups)),
        "n_nonzero_tie_groups": len(nonzero_tied),
        "n_nonzero_tied_units": int(sum(c for _, c in nonzero_tied)),
        "has_ties": bool(tied_groups),
        "max_score": float(unit.max()) if n else 0.0,
        "sum_score": float(unit.sum()) if n else 0.0,
    }


def column_mass_fraction(row: torch.Tensor, column: int) -> float:
    """Share of a readout row's total mass on one column (sink diagnostics: CLS, BOS, ...); 0 for a zero row."""
    total = float(row.sum())
    return float(row[column]) / total if total > 0 else 0.0


# ── full pipeline ───────────────────────────────────────────────────────────
@dataclass
class KResult:
    k: float
    means: torch.Tensor
    stds: torch.Tensor
    thresholds: torch.Tensor
    filtered: torch.Tensor
    aggregated: torch.Tensor
    readout: torch.Tensor
    kept_per_head: list[int]
    readout_row_kept_per_head: list[int]


@dataclass
class RFEMResult:
    adapter: str
    filter_behavior: str
    stats_region: str
    head_rollouts: torch.Tensor
    weights: torch.Tensor
    per_k: dict[float, KResult]
    layer_norms: torch.Tensor | None = None
    standard_rollout: torch.Tensor | None = None
    readout_row_index: int = 0
    meta: dict = field(default_factory=dict)
    variants: dict[str, dict[float, KResult]] = field(default_factory=dict)


def k_sweep(head_rollouts: torch.Tensor, weights: torch.Tensor, *, adapter: str, filter_behavior: str,
            stats_region: str, k_values: Sequence[float], eos_pos: int | None) -> dict[float, KResult]:
    """Filter, aggregate and read out one already-computed rollout for every K."""
    grid = ADAPTERS[adapter].get("grid")
    row_index = eos_pos if adapter == "clip_text" else 0
    per_k = {}
    for k in k_values:
        means, stds, thresholds = k_sigma_statistics(head_rollouts, k=k, stats_region=stats_region)
        filtered = apply_filter(head_rollouts, thresholds, filter_behavior=filter_behavior)
        aggregated = aggregate_heads(filtered, weights)
        if adapter == "bert":
            readout = bert_cls_readout(aggregated)
        elif adapter == "clip_text":
            readout = clip_text_eos_readout(aggregated, eos_pos)
        else:
            readout = clip_vision_patch_readout(aggregated, grid)
        per_k[k] = KResult(
            k=k, means=means, stds=stds, thresholds=thresholds, filtered=filtered, aggregated=aggregated,
            readout=readout,
            kept_per_head=[int((filtered[h] > 0).sum()) for h in range(filtered.shape[0])],
            readout_row_kept_per_head=[int((filtered[h, row_index] > 0).sum()) for h in range(filtered.shape[0])],
        )
    return per_k


def compute_rfem(attentions: Sequence[torch.Tensor], *, adapter: str, filter_behavior: str,
                 k_values: Sequence[float], eos_pos: int | None = None,
                 keep_layer_norms: bool = False, with_standard_rollout: bool = False,
                 sensitivity_variants: Sequence[str] = ()) -> RFEMResult:
    """One per-head rollout, then the locked filter/aggregation/readout for every K.

    ``sensitivity_variants`` (default none) names extra SENSITIVITY_VARIANTS computed from the same rollout and
    weights; they are returned in ``result.variants`` and never alter ``result.per_k``.
    """
    spec = check_adapter(adapter, filter_behavior)
    for name in sensitivity_variants:
        if name not in SENSITIVITY_VARIANTS:
            raise ValueError(f"unknown sensitivity variant {name!r}")
        if SENSITIVITY_VARIANTS[name]["adapter"] != adapter:
            raise ValueError(f"sensitivity variant {name!r} belongs to {SENSITIVITY_VARIANTS[name]['adapter']!r}")
    k_values = [float(k) for k in k_values]
    if not k_values:
        raise ValueError("k_values must be stated explicitly")
    layers = as_layer_list(attentions)
    if len(layers) != spec["layers"] or layers[0].shape[0] != spec["heads"]:
        raise ValueError(f"{adapter}: expected {spec['layers']} layers x {spec['heads']} heads, got "
                         f"{len(layers)} x {layers[0].shape[0]}")
    if adapter == "clip_text" and eos_pos is None:
        raise ValueError("clip_text requires eos_pos")
    if adapter != "clip_text" and eos_pos is not None:
        raise ValueError(f"eos_pos is only meaningful for clip_text, not {adapter}")

    if keep_layer_norms:
        head_rollouts, layer_norms = per_head_rollout(layers, return_layer_norms=True)
    else:
        head_rollouts, layer_norms = per_head_rollout(layers), None
    weights = head_weights(head_rollouts)
    row_index = eos_pos if adapter == "clip_text" else 0

    per_k = k_sweep(head_rollouts, weights, adapter=adapter, filter_behavior=filter_behavior,
                    stats_region=spec["stats_region"], k_values=k_values, eos_pos=eos_pos)
    variants = {
        name: k_sweep(head_rollouts, weights, adapter=adapter,
                      filter_behavior=SENSITIVITY_VARIANTS[name]["filter_behavior"],
                      stats_region=SENSITIVITY_VARIANTS[name]["stats_region"], k_values=k_values, eos_pos=eos_pos)
        for name in sensitivity_variants
    }
    std = standard_rollout(layers, clamp=spec["standard_rollout_clamp"]) if with_standard_rollout else None
    return RFEMResult(adapter=adapter, filter_behavior=filter_behavior, stats_region=spec["stats_region"],
                      head_rollouts=head_rollouts, weights=weights, per_k=per_k, layer_norms=layer_norms,
                      standard_rollout=std, readout_row_index=row_index, variants=variants,
                      meta={"baseline_mode": BASELINE_MODE, "T": int(head_rollouts.shape[-1]),
                            "H": int(head_rollouts.shape[0]), "L": len(layers),
                            "device": str(head_rollouts.device), "dtype": str(head_rollouts.dtype)})


def rfem_diagnostics(result: RFEMResult, unit_indices: Sequence[int] | None = None,
                     sink_column: int | None = None) -> dict:
    """Per-K diagnostics over the ranked units of the readout plus thresholds, weights and survival counts."""
    out = {"head_weights": [float(w) for w in result.weights], "sum_head_weights": float(result.weights.sum()),
           "per_k": {}}
    for k, kr in result.per_k.items():
        entry = score_diagnostics(kr.readout, unit_indices)
        entry.update({
            "means": [float(x) for x in kr.means],
            "stds": [float(x) for x in kr.stds],
            "thresholds": [float(x) for x in kr.thresholds],
            "kept_per_head": kr.kept_per_head,
            "readout_row_kept_per_head": kr.readout_row_kept_per_head,
        })
        if sink_column is not None:
            row = result.per_k[k].aggregated[result.readout_row_index]
            entry["readout_row_sink_mass_fraction"] = column_mass_fraction(row, sink_column)
        out["per_k"][k] = entry
    if sink_column is not None:
        row = result.head_rollouts[:, result.readout_row_index, :]
        out["prefilter_sink_mass_per_head"] = [float(row[h, sink_column]) for h in range(row.shape[0])]
    return out


# ── TRDP1 display exclusion (recorded for regression only; not the metric rule) ─
TRDP1_PUNCT = set(".,!?;:'\"()-")


def trdp1_display_indices(tokens: Sequence[str], *, adapter: str) -> list[int]:
    if adapter == "bert":
        return [i for i, t in enumerate(tokens) if t not in ("[CLS]", "[SEP]", "[PAD]") and t not in TRDP1_PUNCT]
    if adapter == "clip_text":
        return [i for i, t in enumerate(tokens)
                if t not in ("<|startoftext|>", "<|endoftext|>") and t.replace("</w>", "") not in TRDP1_PUNCT]
    raise ValueError(f"no TRDP1 token display rule for {adapter!r}")
