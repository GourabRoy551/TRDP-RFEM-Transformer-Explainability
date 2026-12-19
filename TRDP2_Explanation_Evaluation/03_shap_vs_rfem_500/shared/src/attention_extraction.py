"""Frozen-model attention extraction mirroring the TRDP1 get_attentions() functions (offline, eval mode).

Differences from TRDP1 are limited to loading hygiene: local_files_only=True, an explicit device, TF32 disabled
on CUDA, and assertions that eager attention returned all layers. Tokenization, padding, EOS trimming and image
preprocessing are the TRDP1 calls (SPEC_LOCK.md §2).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path  # noqa: E402

import torch  # noqa: E402

BERT_MODEL = "textattack/bert-base-uncased-SST-2"
CLIP_MODEL = "openai/clip-vit-base-patch32"
BERT_REVISION = "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def configure_numerics(device: torch.device | str) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def _quiet_transformers():
    import transformers

    transformers.logging.set_verbosity_error()
    return transformers


def _check_attentions(model, attentions, layers: int, heads: int):
    if model.config._attn_implementation != "eager":
        raise RuntimeError(f"expected eager attention, got {model.config._attn_implementation}")
    if attentions is None or len(attentions) != layers or attentions[0].shape[1] != heads:
        raise RuntimeError("model did not return the expected attention tensors")


# ── BERT ────────────────────────────────────────────────────────────────────
def load_bert(device="cpu"):
    _quiet_transformers()
    from transformers import BertForSequenceClassification, BertTokenizer

    device = configure_numerics(device)
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL, local_files_only=True, revision=BERT_REVISION)
    model = BertForSequenceClassification.from_pretrained(
        BERT_MODEL, local_files_only=True, revision=BERT_REVISION, output_attentions=True).eval().to(device)
    return tokenizer, model


def bert_attentions(tokenizer, model, text: str) -> dict:
    """rfem_pipeline.get_attentions: tokenizer(text) without padding/truncation, all 12 layers x 12 heads."""
    device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    with torch.no_grad():
        outputs = model(**{k: v.to(device) for k, v in inputs.items()})
    _check_attentions(model, outputs.attentions, 12, 12)
    return {"tokens": tokens, "input_ids": inputs["input_ids"][0].tolist(), "attentions": outputs.attentions,
            "logits": outputs.logits[0].detach().cpu()}


# ── CLIP text ───────────────────────────────────────────────────────────────
def load_clip_text(device="cpu"):
    _quiet_transformers()
    from transformers import CLIPTextModel, CLIPTokenizer

    device = configure_numerics(device)
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL, local_files_only=True, revision=CLIP_REVISION)
    model = CLIPTextModel.from_pretrained(
        CLIP_MODEL, local_files_only=True, revision=CLIP_REVISION, output_attentions=True).eval().to(device)
    return tokenizer, model


def clip_text_attentions(tokenizer, model, text: str) -> dict:
    """rfem_clip_pipeline.get_attentions: pad to 77, eos_pos = argmax(ids), trim to [:, :, :T, :T]."""
    device = next(model.parameters()).device
    inputs = tokenizer(text, padding="max_length", max_length=77, return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    eos_pos = int(input_ids.argmax().item())
    if int(input_ids[eos_pos]) != tokenizer.eos_token_id:
        raise RuntimeError("argmax(input_ids) is not the EOS token")
    T = eos_pos + 1
    with torch.no_grad():
        outputs = model(**{k: v.to(device) for k, v in inputs.items()})
    _check_attentions(model, outputs.attentions, 12, 8)
    attentions = tuple(att[:, :, :T, :T] for att in outputs.attentions)
    tokens = tokenizer.convert_ids_to_tokens(input_ids[:T].tolist())
    return {"tokens": tokens, "input_ids": input_ids[:T].tolist(), "attentions": attentions,
            "eos_pos": T - 1, "untrimmed_eos_pos": eos_pos}


# ── CLIP vision ─────────────────────────────────────────────────────────────
def load_clip_vision(device="cpu"):
    _quiet_transformers()
    from transformers import CLIPImageProcessor, CLIPVisionModel

    device = configure_numerics(device)
    processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL, local_files_only=True, revision=CLIP_REVISION)
    model = CLIPVisionModel.from_pretrained(
        CLIP_MODEL, local_files_only=True, revision=CLIP_REVISION, output_attentions=True).eval().to(device)
    return processor, model


def clip_pixel_values(processor, image_path: Path) -> torch.Tensor:
    """rfem_clip_vision_pipeline.load_image_for_clip (model input only): RGB, shortest edge 224, centre crop."""
    from PIL import Image

    with Image.open(image_path) as image:
        pil = image.convert("RGB")
    return processor(images=pil, return_tensors="pt")["pixel_values"]


def clip_vision_attentions(model, pixel_values: torch.Tensor) -> dict:
    device = next(model.parameters()).device
    if tuple(pixel_values.shape) != (1, 3, 224, 224):
        raise ValueError(f"expected (1, 3, 224, 224) pixel values, got {tuple(pixel_values.shape)}")
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values.to(device))
    _check_attentions(model, outputs.attentions, 12, 12)
    if outputs.attentions[0].shape[-1] != 50:
        raise RuntimeError("expected 50 vision tokens")
    return {"attentions": outputs.attentions}
