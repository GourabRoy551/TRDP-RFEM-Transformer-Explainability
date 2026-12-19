"""Unit tests of the shared core: shapes, normalization, causal zeros, layer order, readouts, ranking, diagnostics,
and the explicit adapter/filter contract."""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import rfem_core as core
from conftest import FIXTURES

ROOT = Path(__file__).resolve().parents[2]


def random_attentions(L=12, H=12, T=6, causal=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(L):
        logits = torch.randn(1, H, T, T, generator=g) * 2
        if causal:
            logits = logits.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        out.append(torch.softmax(logits, dim=-1))
    return tuple(out)


def run(adapter, attentions, eos_pos=None, k_values=core.K_VALUES):
    return core.compute_rfem(attentions, adapter=adapter, filter_behavior=core.ADAPTERS[adapter]["filter_behavior"],
                             k_values=k_values, eos_pos=eos_pos, keep_layer_norms=True, with_standard_rollout=True)


# ── contract ────────────────────────────────────────────────────────────────
def test_adapters_match_spec_lock():
    spec = json.loads((ROOT / "SPEC_LOCK.json").read_text(encoding="utf-8"))
    assert list(core.K_VALUES) == spec["k_values"] == [0.0, 0.3, 0.5, 1.0]
    assert core.BASELINE_MODE == spec["baseline_mode"]
    for name, locked in spec["adapters"].items():
        mine = core.ADAPTERS[name]
        assert mine["filter_behavior"] == locked["filter_behavior"]
        assert mine["stats_region"] == locked["stats_region"]
        assert (mine["layers"], mine["heads"]) == (locked["layers"], locked["heads"])
        assert mine["trdp1_script"] == locked["script"]


def test_adapter_and_filter_are_mandatory_keyword_arguments():
    params = inspect.signature(core.compute_rfem).parameters
    for name in ("adapter", "filter_behavior", "k_values"):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params[name].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        core.compute_rfem(random_attentions(), k_values=[0.0])  # type: ignore[call-arg]
    for name in ("apply_filter", "k_sigma_statistics", "standard_rollout"):
        for p in inspect.signature(getattr(core, name)).parameters.values():
            if p.kind is inspect.Parameter.KEYWORD_ONLY:
                assert p.default is inspect.Parameter.empty, (name, p.name)


@pytest.mark.parametrize("adapter,wrong", [("bert", "value_preserving"), ("clip_text", "value_preserving"),
                                           ("clip_vision", "binary_indicator"), ("bert", "made_up")])
def test_mismatched_filter_is_rejected(adapter, wrong):
    with pytest.raises(ValueError):
        core.compute_rfem(random_attentions(H=core.ADAPTERS[adapter]["heads"]), adapter=adapter,
                          filter_behavior=wrong, k_values=[0.0], eos_pos=5 if adapter == "clip_text" else None)


def test_wrong_shapes_rejected():
    with pytest.raises(ValueError):
        run("bert", random_attentions(L=11))
    with pytest.raises(ValueError):
        run("clip_text", random_attentions(H=12, causal=True), eos_pos=5)
    with pytest.raises(ValueError):
        run("clip_text", random_attentions(H=8, causal=True))  # eos_pos missing
    with pytest.raises(ValueError):
        run("clip_vision", random_attentions(T=10))


# ── normalization, order, shapes ────────────────────────────────────────────
def test_row_sums_after_normalization():
    att = random_attentions(T=9)
    norm = core.residual_row_normalize(att[0][0], clamp=True)
    assert torch.allclose(norm.sum(-1), torch.ones(12, 9), atol=1e-6)
    result = run("bert", att)
    assert torch.allclose(result.layer_norms.sum(-1), torch.ones(12, 12, 9), atol=1e-6)
    assert torch.allclose(result.head_rollouts.sum(-1), torch.ones(12, 9), atol=1e-5)
    assert torch.allclose(result.standard_rollout.sum(-1), torch.ones(9), atol=1e-5)
    zero = torch.zeros(3, 4, 4)
    assert torch.isfinite(core.residual_row_normalize(zero - torch.eye(4), clamp=True)).all()  # clamp guards 0 rows


def test_causal_structural_zeros_preserved():
    T = 7
    result = run("clip_text", random_attentions(H=8, T=T, causal=True), eos_pos=T - 1)
    upper = ~torch.tril(torch.ones(T, T, dtype=torch.bool))
    assert torch.all(result.layer_norms[..., upper] == 0)
    assert torch.all(result.head_rollouts[:, upper] == 0)
    for kr in result.per_k.values():
        assert torch.all(kr.filtered[:, upper] == 0)
        assert torch.all(kr.aggregated[upper] == 0)
    assert torch.allclose(result.head_rollouts[:, 0, 0], torch.ones(8))  # BOS row is e_0
    assert torch.allclose(result.weights, torch.ones(8))                 # => w_h = 1 for every head


def test_twelve_layer_order_is_left_multiplication():
    att = random_attentions(T=5)
    result = run("bert", att)
    for h in (0, 7):
        expected = torch.eye(5)
        for layer in att:
            expected = core.residual_row_normalize(layer[0, h], clamp=True) @ expected
        assert torch.equal(result.head_rollouts[h], expected)
    reversed_result = run("bert", tuple(reversed(att)))
    assert not torch.allclose(reversed_result.head_rollouts, result.head_rollouts)
    assert result.layer_norms.shape == (12, 12, 5, 5)
    for l in (0, 11):
        assert torch.equal(result.layer_norms[l, 3], core.residual_row_normalize(att[l][0, 3], clamp=True))


@pytest.mark.parametrize("adapter,H,T", [("bert", 12, 11), ("clip_text", 8, 9), ("clip_vision", 12, 50)])
def test_tensor_shapes(adapter, H, T):
    eos = T - 1 if adapter == "clip_text" else None
    result = run(adapter, random_attentions(H=H, T=T, causal=adapter == "clip_text"), eos_pos=eos)
    assert result.head_rollouts.shape == (H, T, T)
    assert result.weights.shape == (H,)
    assert set(result.per_k) == set(core.K_VALUES)
    for kr in result.per_k.values():
        assert kr.means.shape == kr.stds.shape == kr.thresholds.shape == (H,)
        assert kr.filtered.shape == (H, T, T) and kr.aggregated.shape == (T, T)
        assert kr.readout.shape == ((49,) if adapter == "clip_vision" else (T,))


def test_vision_readout_has_exactly_49_patches_row_major():
    agg = torch.arange(50 * 50, dtype=torch.float32).reshape(50, 50)
    patches = core.clip_vision_patch_readout(agg)
    assert patches.numel() == 49
    assert torch.equal(patches, agg[0, 1:])
    grid = core.patches_to_grid(patches)
    for p in (0, 6, 7, 24, 48):
        r, c = core.patch_coordinates(p)
        assert grid[r, c] == float(agg[0, p + 1])
    assert core.patch_coordinates(8) == (1, 1) and core.patch_coordinates(48) == (6, 6)
    with pytest.raises(ValueError):
        core.clip_vision_patch_readout(torch.zeros(49, 49))


def test_text_readout_rows():
    agg = torch.arange(36, dtype=torch.float32).reshape(6, 6)
    assert torch.equal(core.bert_cls_readout(agg), agg[0])
    assert torch.equal(core.clip_text_eos_readout(agg, 5), agg[5])
    with pytest.raises(ValueError):
        core.clip_text_eos_readout(agg, 3)  # untrimmed map


# ── filters, statistics, weights ────────────────────────────────────────────
def test_filters_and_statistics():
    rolled = torch.softmax(torch.randn(3, 6, 6, generator=torch.Generator().manual_seed(1)) * 3, -1)
    _, _, thr = core.k_sigma_statistics(rolled, k=0.5, stats_region="full_matrix")
    binary = core.apply_filter(rolled, thr, filter_behavior="binary_indicator")
    value = core.apply_filter(rolled, thr, filter_behavior="value_preserving")
    assert set(binary.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(binary != 0, value != 0)
    assert torch.equal(value[value != 0], rolled[value != 0])
    m0, s0, t0 = core.k_sigma_statistics(rolled, k=0.0, stats_region="full_matrix")
    assert torch.equal(m0, t0) and torch.allclose(m0, torch.full((3,), 1 / 6))
    tril = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    mc, sc, _ = core.causal_k_sigma_statistics(rolled, k=0.3)
    assert torch.allclose(mc, rolled[:, tril].mean(1)) and torch.allclose(sc, rolled[:, tril].std(1, unbiased=False))
    causal = core.apply_filter(rolled, thr, filter_behavior="value_preserving_causal")
    assert torch.all(causal[:, ~tril] == 0)


def test_weights_and_aggregation():
    rolled = torch.rand(4, 5, 5, generator=torch.Generator().manual_seed(2))
    w = core.head_weights(rolled)
    assert torch.equal(w, rolled.reshape(4, -1).max(1).values)
    filtered = rolled * (rolled > 0.5)
    assert torch.allclose(core.aggregate_heads(filtered, w), (w.view(4, 1, 1) * filtered).sum(0))


def test_all_k_reuse_one_rollout():
    att = random_attentions(T=8)
    result = run("bert", att)
    for k in core.K_VALUES:
        single = run("bert", att, k_values=[k])
        assert torch.equal(single.per_k[k].aggregated, result.per_k[k].aggregated)
    thresholds = [result.per_k[k].thresholds for k in core.K_VALUES]
    assert all(torch.all(a <= b) for a, b in zip(thresholds, thresholds[1:]))


# ── ranking and diagnostics ─────────────────────────────────────────────────
def test_deterministic_tie_breaking():
    scores = [0.2, 0.5, 0.2, 0.0, 0.5, 0.0]
    assert core.stable_rank(scores) == [1, 4, 0, 2, 3, 5]
    assert core.stable_rank(scores, [5, 3, 2, 0]) == [0, 2, 3, 5]
    assert core.stable_rank(torch.tensor(scores)) == core.stable_rank(np.array(scores))
    assert all(core.stable_rank(scores) == [1, 4, 0, 2, 3, 5] for _ in range(20))
    assert core.stable_rank([0.0, -0.0, 0.0]) == [0, 1, 2]
    with pytest.raises(ValueError):
        core.stable_rank([0.1, float("nan")])


def test_empty_map_and_tie_diagnostics():
    empty = core.score_diagnostics([0.0, 0.0, 0.0, 0.7], unit_indices=[0, 1, 2])
    assert empty["is_empty"] and empty["n_nonzero"] == 0 and empty["nonzero_fraction"] == 0.0
    assert empty["n_tied_units"] == 3 and empty["n_nonzero_tied_units"] == 0
    d = core.score_diagnostics([0.3, 0.3, 0.1, 0.0])
    assert not d["is_empty"] and d["n_nonzero"] == 3 and d["nonzero_fraction"] == 0.75
    assert d["n_tie_groups"] == 1 and d["n_nonzero_tied_units"] == 2 and d["n_distinct_scores"] == 3
    assert core.score_diagnostics([])["is_empty"]
    assert core.column_mass_fraction(torch.tensor([3.0, 1.0]), 0) == 0.75
    assert core.column_mass_fraction(torch.zeros(3), 0) == 0.0


def test_rfem_diagnostics_on_fixtures():
    for meta, arrays in FIXTURES:
        att = tuple(torch.from_numpy(a).unsqueeze(0) for a in arrays["raw_attentions"])
        result = run(meta["adapter"], att, eos_pos=meta.get("eos_pos"))
        if meta["adapter"] == "clip_vision":
            units, sink = None, 0
        else:
            units = core.trdp1_display_indices(meta["tokens"], adapter=meta["adapter"])
            sink = 0
        diag = core.rfem_diagnostics(result, units, sink_column=sink)
        assert len(diag["head_weights"]) == result.meta["H"]
        for k, entry in diag["per_k"].items():
            readout = result.per_k[k].readout.numpy()
            values = readout if units is None else readout[units]
            assert entry["is_empty"] == bool(np.all(values == 0))
            assert entry["n_units"] == (49 if units is None else len(units))
            assert len(entry["thresholds"]) == result.meta["H"]


# ── named sensitivity variants (SPEC_AMENDMENT_01) ──────────────────────────
def test_sensitivity_variant_reuses_rollout_and_never_alters_primary():
    att = random_attentions(T=9)
    primary = run("bert", att)
    both = core.compute_rfem(att, adapter="bert", filter_behavior="binary_indicator", k_values=core.K_VALUES,
                             sensitivity_variants=["bert_value_preserving"])
    assert set(both.variants) == {"bert_value_preserving"}
    for k in core.K_VALUES:
        p, v = both.per_k[k], both.variants["bert_value_preserving"][k]
        assert torch.equal(p.aggregated, primary.per_k[k].aggregated)          # primary unchanged
        assert torch.equal(p.thresholds, v.thresholds)                          # same statistics
        assert torch.equal(p.filtered != 0, v.filtered != 0)                    # same survivors
        assert torch.equal(v.filtered[v.filtered != 0], both.head_rollouts.expand_as(v.filtered)[v.filtered != 0])
        assert set(p.filtered.unique().tolist()) <= {0.0, 1.0}
    assert run("bert", att).variants == {}


def test_sensitivity_variant_contract():
    with pytest.raises(ValueError):
        core.compute_rfem(random_attentions(), adapter="bert", filter_behavior="binary_indicator", k_values=[0.0],
                          sensitivity_variants=["not_a_variant"])
    with pytest.raises(ValueError):
        core.compute_rfem(random_attentions(T=50), adapter="clip_vision", filter_behavior="value_preserving",
                          k_values=[0.0], sensitivity_variants=["bert_value_preserving"])
    spec_variant = json.loads((ROOT / "SPEC_AMENDMENT_01.json").read_text(encoding="utf-8"))["variants"]
    for name, entry in core.SENSITIVITY_VARIANTS.items():
        assert spec_variant[name]["filter_behavior"] == entry["filter_behavior"]
        assert spec_variant[name]["adapter"] == entry["adapter"]
