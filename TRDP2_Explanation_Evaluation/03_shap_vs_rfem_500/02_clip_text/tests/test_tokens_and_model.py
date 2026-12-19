"""Tokenizer-level checks on all 500 frozen sentences (no RFEM run) and model identity checks."""

import json

import torch

import generate as gen
from p01_paths import TEXT_SHAP_DIR
from text_word_units import map_token_indices, shap_masker_module, split_units


def shap_clip_records():
    with (TEXT_SHAP_DIR / "outputs" / "checkpoints" / "clip_shap_records.jsonl").open(encoding="utf-8") as stream:
        return {r["sentence_id"]: r for r in map(json.loads, stream)}


def test_all_500_units_and_bpe_assignment_match_shap(models):
    tokenizer = models["tokenizer"]
    shap = shap_clip_records()
    rows = gen.evaluation_rows()
    assert len(shap) == 500
    for row in rows:
        units = split_units(row["text"])
        mine = map_token_indices(tokenizer, row["text"], units)
        rec = shap[row["sentence_id"]]
        assert [u.text for u in units] == rec["words"]
        assert [int(u.is_content) for u in units] == rec["is_content"]
        assert mine["tokens_per_unit"] == rec["tokens_per_unit"], row["sentence_id"]
        assert mine["unassigned_tokens"] == 0 and not mine["units_without_tokens"]
        theirs = shap_masker_module().map_tokens_to_units(tokenizer, row["text"], units)
        assert theirs["tokens_per_unit"] == mine["tokens_per_unit"]


def test_all_500_true_eos_and_padding(models):
    tokenizer = models["tokenizer"]
    for row in gen.evaluation_rows():
        enc = tokenizer(row["text"], padding="max_length", max_length=77)
        ids = enc["input_ids"]
        eos = ids.index(tokenizer.eos_token_id)
        assert eos == int(torch.tensor(ids).argmax()) == int(row["clip_bpe_token_count"]) - 1
        assert all(i == tokenizer.pad_token_id for i in ids[eos + 1:])
        assert sum(enc["attention_mask"]) == eos + 1


def test_text_encoder_is_the_shap_checkpoint(models):
    """The RFEM CLIPTextModel and the SHAP scorer's CLIPModel.text_model hold identical weights.

    The SHAP scorer runs with transformers' default SDPA attention (no attention tensors are returned), the RFEM
    model with eager attention; their hidden states therefore agree only to float32 kernel precision.
    """
    tokenizer, text_model, scorer = models["tokenizer"], models["text_model"], models["scorer"]
    shap_params = dict(scorer.model.text_model.named_parameters())
    rfem_params = dict(text_model.text_model.named_parameters())
    assert set(rfem_params) == set(shap_params) and len(rfem_params) > 100
    for name, p in rfem_params.items():
        assert torch.equal(p, shap_params[name].to(p.device)), name
    assert text_model.config._attn_implementation == "eager"
    enc = tokenizer("The film is a beautiful and moving portrait of human resilience.", padding="max_length",
                    max_length=77, return_tensors="pt")
    with torch.no_grad():
        a = text_model(**enc).last_hidden_state
        b = scorer.model.text_model(**enc).last_hidden_state
    assert torch.allclose(a, b.to(a.device), atol=1e-4, rtol=0)


def test_scorer_reproduces_stored_shap_scores_on_a_sample(models):
    import csv

    with (TEXT_SHAP_DIR / "outputs" / "values" / "model_scores.csv").open(encoding="utf-8") as stream:
        ref = {r["sentence_id"]: r for r in csv.DictReader(stream) if r["model"] == "clip"}
    rows = gen.evaluation_rows()[::50]
    for row in rows:
        s = models["scorer"]([row["text"]])[0]
        r = ref[row["sentence_id"]]
        assert abs(s[0] - float(r["neg_score"])) <= 1e-5 and abs(s[1] - float(r["pos_score"])) <= 1e-5
        assert ("POS" if s[2] > 0 else "NEG") == r["prediction"]
