"""Model-level checks: the shared extraction reproduces TRDP1's attentions exactly (CPU), the end-to-end pipeline
reproduces TRDP1 readouts for all K, the authoritative scripts still regenerate the fixtures, and CPU/GPU agree."""

import numpy as np
import pytest
import torch

import attention_extraction as ex
import rfem_core as core
from conftest import FIXTURES, fixture_by_id
from core_validation import K_VALUES

TEXT = {meta["sample_id"]: meta["text"] for meta, _ in FIXTURES if meta["adapter"] == "bert"}


@pytest.fixture(scope="module")
def bert():
    return ex.load_bert("cpu")


@pytest.fixture(scope="module")
def clip_text():
    return ex.load_clip_text("cpu")


@pytest.fixture(scope="module")
def clip_vision():
    return ex.load_clip_vision("cpu")


def _assert_readouts(result, arrays, vision=False):
    for i, k in enumerate(K_VALUES):
        ref = arrays[f"k{i}_readout_row"][1:] if vision else arrays[f"k{i}_readout_row"]
        assert np.array_equal(result.per_k[k].readout.numpy(), ref), f"K={k}"


@pytest.mark.parametrize("sid", sorted(TEXT))
def test_bert_extraction_and_pipeline_match_trdp1(bert, sid):
    meta, arrays = fixture_by_id(f"bert_{sid}")
    out = ex.bert_attentions(*bert, meta["text"])
    assert out["tokens"] == meta["tokens"]
    assert np.array_equal(np.stack([a[0].numpy() for a in out["attentions"]]), arrays["raw_attentions"])
    assert np.array_equal(out["logits"].numpy(), arrays["logits"])
    result = core.compute_rfem(out["attentions"], adapter="bert", filter_behavior="binary_indicator",
                               k_values=K_VALUES)
    _assert_readouts(result, arrays)


@pytest.mark.parametrize("sid", sorted(TEXT))
def test_clip_text_extraction_and_pipeline_match_trdp1(clip_text, sid):
    meta, arrays = fixture_by_id(f"clip_text_{sid}")
    out = ex.clip_text_attentions(*clip_text, meta["text"])
    assert out["tokens"] == meta["tokens"] and out["eos_pos"] == meta["eos_pos"]
    assert np.array_equal(np.stack([a[0].numpy() for a in out["attentions"]]), arrays["raw_attentions"])
    result = core.compute_rfem(out["attentions"], adapter="clip_text", filter_behavior="value_preserving_causal",
                               k_values=K_VALUES, eos_pos=out["eos_pos"], with_standard_rollout=True)
    _assert_readouts(result, arrays)
    assert np.array_equal(result.standard_rollout.numpy(), arrays["standard_rollout"])


@pytest.mark.parametrize("sid", ["I1", "I2"])
def test_clip_vision_extraction_and_pipeline_match_trdp1(clip_vision, sid):
    meta, arrays = fixture_by_id(f"clip_vision_{sid}")
    processor, model = clip_vision
    pixel_values = ex.clip_pixel_values(processor, meta["image_path"])
    assert np.array_equal(pixel_values.numpy(), arrays["pixel_values"])
    out = ex.clip_vision_attentions(model, pixel_values)
    assert np.array_equal(np.stack([a[0].numpy() for a in out["attentions"]]), arrays["raw_attentions"])
    result = core.compute_rfem(out["attentions"], adapter="clip_vision", filter_behavior="value_preserving",
                               k_values=K_VALUES)
    _assert_readouts(result, arrays, vision=True)
    assert all(result.per_k[k].readout.numel() == 49 for k in K_VALUES)


def test_deterministic_rerun(bert):
    a = ex.bert_attentions(*bert, TEXT["S1"])
    b = ex.bert_attentions(*bert, TEXT["S1"])
    ra = core.compute_rfem(a["attentions"], adapter="bert", filter_behavior="binary_indicator", k_values=K_VALUES)
    rb = core.compute_rfem(b["attentions"], adapter="bert", filter_behavior="binary_indicator", k_values=K_VALUES)
    for k in K_VALUES:
        assert torch.equal(ra.per_k[k].aggregated, rb.per_k[k].aggregated)


def test_live_trdp1_reproduces_fixtures():
    """Re-run the authoritative snapshot functions now and compare with the stored fixtures bit for bit."""
    from generate_golden_fixtures import generate

    stored = {f"{m['adapter']}_{m['sample_id']}": a for m, a in FIXTURES}
    for record in generate():
        fid = f"{record['adapter']}_{record['sample_id']}"
        for key, value in record["arrays"].items():
            assert np.array_equal(value, stored[fid][key]), (fid, key)


# ── CPU / GPU agreement on a tiny fixture ───────────────────────────────────
GPU_ATOL = 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("fid", ["bert_S2", "clip_text_S2", "clip_vision_I1"])
def test_cpu_gpu_core_agreement(fid):
    ex.configure_numerics("cuda")
    meta, arrays = fixture_by_id(fid)
    att = [torch.from_numpy(a).unsqueeze(0) for a in arrays["raw_attentions"]]
    kwargs = dict(adapter=meta["adapter"], filter_behavior=core.ADAPTERS[meta["adapter"]]["filter_behavior"],
                  k_values=K_VALUES, eos_pos=meta.get("eos_pos"))
    cpu = core.compute_rfem(att, **kwargs)
    gpu = core.compute_rfem([a.cuda() for a in att], **kwargs)
    assert torch.allclose(gpu.head_rollouts.cpu(), cpu.head_rollouts, atol=GPU_ATOL, rtol=0)
    assert torch.allclose(gpu.weights.cpu(), cpu.weights, atol=GPU_ATOL, rtol=0)
    for k in K_VALUES:
        c, g = cpu.per_k[k], gpu.per_k[k]
        assert torch.allclose(g.thresholds.cpu(), c.thresholds, atol=GPU_ATOL, rtol=0)
        # survival may only differ where the entry sits within the tolerance of its threshold
        margin = (cpu.head_rollouts - c.thresholds.view(-1, 1, 1)).abs()
        flips = (g.filtered.cpu() != 0) != (c.filtered != 0)
        assert torch.all(margin[flips] <= GPU_ATOL), f"{fid} K={k}: survival flip far from threshold"
        if not flips.any():
            assert torch.allclose(g.readout.cpu(), c.readout, atol=GPU_ATOL, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_gpu_model_attention_agreement(clip_vision):
    meta, arrays = fixture_by_id("clip_vision_I1")
    processor, cpu_model = clip_vision
    _, gpu_model = ex.load_clip_vision("cuda")  # TF32 disabled by configure_numerics
    pixel_values = torch.from_numpy(arrays["pixel_values"])
    gpu_att = ex.clip_vision_attentions(gpu_model, pixel_values)["attentions"]
    diff = max(float((g.cpu()[0] - torch.from_numpy(c)).abs().max()) for g, c in zip(gpu_att, arrays["raw_attentions"]))
    assert diff < 1e-4, diff
