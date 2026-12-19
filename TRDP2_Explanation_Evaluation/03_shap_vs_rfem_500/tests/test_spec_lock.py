"""SPEC_LOCK is checked mechanically: line anchors against the snapshots, and the snapshot functions themselves
executed on toy tensors to resolve filter behavior, statistics region, multiplication order and weighting."""

import pytest
import torch

from conftest import load_snapshot_functions, snapshot_constant
from p01_paths import BASELINE_MODE, EXPERIMENTS, K_VALUES, SNAPSHOT_DIR, TRDP1_SCRIPTS, read_json

SCRIPTS = {key: path.name for key, path in TRDP1_SCRIPTS.items()}


def test_anchors_match_snapshot_and_live_source(spec):
    for anchor in spec["anchors"]:
        for folder in (SNAPSHOT_DIR, TRDP1_SCRIPTS["bert"].parent):
            lines = (folder / anchor["script"]).read_text(encoding="utf-8").splitlines()
            assert anchor["contains"] in lines[anchor["line"] - 1], (folder, anchor)


def test_k_values_everywhere(spec):
    assert spec["k_values"] == K_VALUES == [0.0, 0.3, 0.5, 1.0]
    for key, script in SCRIPTS.items():
        assert snapshot_constant(script, "K_VALUES") == K_VALUES
        config = read_json(EXPERIMENTS[key] / "config" / "experiment_config.json")
        assert config["k_values"] == K_VALUES
    assert "no best K" in spec["k_selection"]


def test_baseline_mode(spec):
    assert spec["baseline_mode"] == BASELINE_MODE == "literal_trdp1"
    for key in SCRIPTS:
        config = read_json(EXPERIMENTS[key] / "config" / "experiment_config.json")
        assert config["baseline_mode"] == "literal_trdp1"
        assert config["filter_behavior"] == spec["adapters"][key]["filter_behavior"]
        assert config["stats_region"] == spec["adapters"][key]["stats_region"]


def _toy_rollout(T=5, H=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(H, T, T, generator=g) * 3, dim=-1)


def _filter_behavior(script, func_name, rolled, k):
    fn = load_snapshot_functions(script, [func_name])[func_name]
    out = fn(rolled, k=k)
    masks, means, stds, thresholds = out[0], out[1], out[2], out[3]
    survivors = masks != 0
    if torch.all(masks[survivors] == 1.0) and not torch.allclose(rolled[survivors], torch.ones_like(rolled[survivors])):
        behavior = "binary_indicator"
    elif torch.equal(masks[survivors], rolled[survivors]):
        behavior = "value_preserving"
    else:
        behavior = "other"
    return behavior, masks, means, stds, thresholds


def test_bert_filter_is_binary_full_matrix(spec):
    rolled = _toy_rollout()
    behavior, masks, means, stds, thr = _filter_behavior(SCRIPTS["bert"], "rfem_k_sigma_filter", rolled, 0.5)
    assert behavior == "binary_indicator" == spec["adapters"]["bert"]["filter_behavior"]
    flat = rolled.reshape(3, -1)
    assert torch.allclose(means, flat.mean(1)) and torch.allclose(stds, flat.std(1, unbiased=False))
    assert torch.equal(masks, (rolled >= thr.view(-1, 1, 1)).float())


def test_clip_text_filter_is_value_preserving_lower_triangle(spec):
    T = 6
    rolled = torch.tril(_toy_rollout(T=T))
    rolled = rolled / rolled.sum(-1, keepdim=True)
    behavior, masks, means, stds, thr = _filter_behavior(SCRIPTS["clip_text"], "rfem_k_sigma_filter_causal",
                                                         rolled, 0.3)
    assert behavior == "value_preserving"
    assert spec["adapters"]["clip_text"]["filter_behavior"] == "value_preserving_causal"
    tril = torch.tril(torch.ones(T, T, dtype=torch.bool))
    lower = rolled[:, tril]
    assert torch.allclose(means, lower.mean(1)) and torch.allclose(stds, lower.std(1, unbiased=False))
    assert torch.all(masks[:, ~tril] == 0)


def test_clip_vision_filter_is_value_preserving_full_matrix(spec):
    rolled = _toy_rollout(T=7)
    behavior, masks, means, stds, thr = _filter_behavior(SCRIPTS["clip_vision"], "rfem_k_sigma_filter", rolled, 1.0)
    assert behavior == "value_preserving" == spec["adapters"]["clip_vision"]["filter_behavior"]
    flat = rolled.reshape(3, -1)
    assert torch.allclose(means, flat.mean(1)) and torch.allclose(stds, flat.std(1, unbiased=False))


@pytest.mark.parametrize("key", sorted(SCRIPTS))
def test_rollout_multiplication_order_and_normalization(key):
    fn = load_snapshot_functions(SCRIPTS[key], ["rfem_per_head_rollout"])["rfem_per_head_rollout"]
    T, H = 4, 2
    layers = [_toy_rollout(T=T, H=H, seed=s).unsqueeze(0) for s in range(3)]
    if key == "clip_text":
        layers = [torch.tril(a) / torch.tril(a).sum(-1, keepdim=True) for a in layers]
    rolled, _ = fn(tuple(layers), debug_head=0)
    eye = torch.eye(T)
    for h in range(H):
        norms = [(a[0, h] + eye) / (a[0, h] + eye).sum(-1, keepdim=True) for a in layers]
        assert torch.allclose(rolled[h], norms[2] @ norms[1] @ norms[0], atol=1e-6)
        assert not torch.allclose(rolled[h], norms[0] @ norms[1] @ norms[2], atol=1e-6)
    assert torch.allclose(rolled.sum(-1), torch.ones(H, T), atol=1e-6)


@pytest.mark.parametrize("key", sorted(SCRIPTS))
def test_weights_are_prefilter_max_and_unnormalized(key):
    fn = load_snapshot_functions(SCRIPTS[key], ["rfem_aggregate_heads_weighted"])["rfem_aggregate_heads_weighted"]
    rolled = _toy_rollout(T=5, H=3)
    masks = torch.where(rolled > 0.3, rolled, torch.zeros_like(rolled))
    agg, weights = fn(masks, rolled)
    assert torch.equal(weights, rolled.reshape(3, -1).max(1).values)
    assert torch.allclose(agg, (weights.view(3, 1, 1) * masks).sum(0))


def test_readout_rows(spec):
    assert "row 0" in spec["adapters"]["bert"]["readout"]
    assert "eos_pos" in spec["adapters"]["clip_text"]["readout"]
    assert "49 values" in spec["adapters"]["clip_vision"]["readout"]
    assert snapshot_constant(SCRIPTS["clip_vision"], "IMAGE_SIZE") == 224
    assert snapshot_constant(SCRIPTS["clip_vision"], "PATCH_SIZE") == 32
    assert snapshot_constant(SCRIPTS["bert"], "SPECIAL_TOKENS") == ("[CLS]", "[SEP]", "[PAD]")
    assert snapshot_constant(SCRIPTS["clip_text"], "BOS_TOKEN") == "<|startoftext|>"
    assert snapshot_constant(SCRIPTS["clip_text"], "EOS_TOKEN") == "<|endoftext|>"

def test_spec_lock_md_covers_required_topics(root):
    text = (root / "SPEC_LOCK.md").read_text(encoding="utf-8")
    for topic in ["K values", "Multiplication order", "normaliz", "Filter", "head weights", "Readout",
                  "exclusion", "Tie-breaking", "Discrepancies", "binar"]:
        assert topic.lower() in text.lower(), topic
