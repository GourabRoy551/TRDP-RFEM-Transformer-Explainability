"""Whole-word mapping equals the completed SHAP experiment's units and token-to-unit assignment."""

import json

import pytest

from p01_paths import TEXT_SHAP_DIR
from word_units import map_token_indices, masker_version, shap_masker_module, split_units, word_scores_from_tokens

EDGE_CASES = [
    "it is n't heavy-handed , but the son 's -lrb- mr. smith -rrb- story ... works .",
    "a 1.5 star movie -- '70s camp , i 'd say .",
    "un-bear-able",
    "!",
]


def shap_records():
    with (TEXT_SHAP_DIR / "outputs" / "checkpoints" / "bert_shap_records.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def test_masker_version_matches_shap_experiment():
    assert masker_version() == "whole_word_v3_clitic_merge_no_boundary_placeholders"


@pytest.mark.parametrize("text", EDGE_CASES)
def test_mapping_matches_shap_function_on_edge_cases(bert, text):
    tokenizer, _ = bert
    units = split_units(text)
    mine = map_token_indices(tokenizer, text, units)
    theirs = shap_masker_module().map_tokens_to_units(tokenizer, text, units)
    assert mine["tokens_per_unit"] == theirs["tokens_per_unit"]
    assert mine["unassigned_tokens"] == theirs["unassigned_tokens"] == 0
    assert mine["tokens_spanning_multiple_units"] == theirs["tokens_spanning_multiple_units"]


def test_clitic_hyphen_bracket_units(bert):
    tokenizer, _ = bert
    units = split_units(EDGE_CASES[0])
    words = [u.text for u in units]
    assert "is n't" in words and "heavy-handed" in words and "son 's" in words and "mr." in words
    kinds = {u.text: (u.kind, u.is_content) for u in units}
    assert kinds["-lrb-"] == ("bracket", False) and kinds["..."] == ("punctuation", False)
    mapping = map_token_indices(tokenizer, EDGE_CASES[0], units)
    multi = {units[i].text for i, pieces in enumerate(mapping["tokens_per_unit"]) if len(pieces) > 1}
    assert {"is n't", "heavy-handed", "son 's"} <= multi


def test_all_500_sentences_match_shap_units_and_tokens(bert):
    """Tokenizer-only check (no RFEM run): units, content flags and token assignment for every frozen sentence."""
    tokenizer, _ = bert
    records = shap_records()
    assert len(records) == 500
    for rec in records:
        units = split_units(rec_text(rec))
        mapping = map_token_indices(tokenizer, rec_text(rec), units)
        assert [u.text for u in units] == rec["words"], rec["sentence_id"]
        assert [int(u.is_content) for u in units] == rec["is_content"]
        assert [u.kind for u in units] == rec["unit_kinds"]
        assert mapping["tokens_per_unit"] == rec["tokens_per_unit"], rec["sentence_id"]
        assert mapping["unassigned_tokens"] == 0 and not mapping["units_without_tokens"]


_TEXTS = {}


def rec_text(rec):
    if not _TEXTS:
        import csv
        from generate import EXP

        with (EXP / "data" / "evaluation_500.csv").open(encoding="utf-8", newline="") as stream:
            _TEXTS.update({r["sentence_id"]: r["text"] for r in csv.DictReader(stream)})
    return _TEXTS[rec["sentence_id"]]


def test_word_scores_sum_subwords_and_drop_specials():
    assert word_scores_from_tokens([9.0, 0.5, 0.25, 1.0, 9.0], [-1, 0, 0, 1, -1], 3) == [0.75, 1.0, 0.0]
