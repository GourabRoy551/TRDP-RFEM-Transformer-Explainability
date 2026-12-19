"""Generator behavior: settings, inputs, records, determinism, resume, checkpoints and failure records."""

import copy

import pytest

import generate as gen
from conftest import EXP
from p01_paths import read_json

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def strip(record):
    record = copy.deepcopy(record)
    for key in gen.VOLATILE_KEYS:
        record.pop(key, None)
    return record


def test_settings_are_locked(settings):
    assert settings["baseline_mode"] == "literal_trdp1"
    assert settings["primary_filter_behavior"] == "binary_indicator"
    assert settings["sensitivity_variants"] == {"bert_value_preserving": "value_preserving"}
    assert settings["k_values"] == [0.0, 0.3, 0.5, 1.0]
    assert settings["model"]["name_or_path"] == "textattack/bert-base-uncased-SST-2"
    assert settings["model"]["local_files_only"] is True
    assert settings["device"] == "cpu" and settings["checkpoint_interval"] == 25
    assert gen.load_settings("cpu")["signature"] == settings["signature"]
    assert gen.load_settings("cuda")["signature"] != settings["signature"]


def test_inputs():
    rows = gen.evaluation_rows()
    assert len(rows) == 500 and rows[0]["sentence_id"] == "EV00001" and rows[-1]["sentence_id"] == "EV00500"
    assert [r["row_index"] for r in rows] == list(range(500))
    subset = gen.evaluation_rows(["EV00010", "EV00002"])
    assert [r["sentence_id"] for r in subset] == ["EV00002", "EV00010"]  # manifest order, not request order
    with pytest.raises(KeyError):
        gen.evaluation_rows(["S1"])
    reg = gen.regression_rows()
    assert [r["sentence_id"] for r in reg] == [f"S{i}" for i in range(1, 11)]
    assert not {r["sentence_id"] for r in reg} & {r["sentence_id"] for r in rows}


def test_record_contents(bert, settings):
    tokenizer, model = bert
    row = gen.evaluation_rows(["EV00022"])[0]
    rec = gen.build_record(row, tokenizer, model, settings)
    T = rec["attention"]["T"]
    assert (rec["attention"]["layers"], rec["attention"]["heads"]) == (12, 12)
    assert rec["tokens"][0] == "[CLS]" and rec["tokens"][-1] == "[SEP]" and len(rec["tokens"]) == T
    assert rec["unit_of_token"][0] == rec["unit_of_token"][-1] == -1
    assert len(rec["rfem"]["head_weights"]) == 12
    for variant in gen.VARIANTS:
        block = rec["rfem"]["variants"][variant]
        assert sorted(block["per_k"]) == K_KEYS
        for key in K_KEYS:
            e = block["per_k"][key]
            assert len(e["token_scores"]) == T and len(e["word_scores"]) == rec["units"]["n_units"]
            assert len(e["thresholds"]) == 12
            assert sorted(e["content_ranking"]) == [i for i, c in enumerate(rec["units"]["is_content"]) if c]
            assert e["ranking_is_meaningful"] is (not e["is_empty"])
    mo = rec["model_output"]
    assert mo["margin"] == mo["pos_logit"] - mo["neg_logit"]
    assert mo["prediction"] == ("POS" if mo["margin"] > 0 else "NEG")


def test_binary_scores_bounded_and_variant_shares_survivors(bert, settings):
    tokenizer, model = bert
    rec = gen.build_record(gen.regression_rows()[0], tokenizer, model, settings)
    weights = rec["rfem"]["head_weights"]
    for key in K_KEYS:
        block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"][key]
        assert all(0.0 <= score <= sum(weights) + 1e-6 for score in block["token_scores"])
        value = rec["rfem"]["variants"]["bert_value_preserving"]["per_k"][key]
        assert [p == 0 for p in block["token_scores"]] == [v == 0 for v in value["token_scores"]]


def test_run_resume_failures_and_checkpoints(tmp_path, settings, monkeypatch):
    rows = gen.evaluation_rows(["EV00001", "EV00002", "EV00003", "EV00298"])
    calls = []
    original = gen.checkpoint
    monkeypatch.setattr(gen, "checkpoint", lambda *a, **k: calls.append(k.get("final")) or original(*a, **k))
    local = dict(settings, checkpoint_interval=2)

    ref = gen.run(rows, tmp_path / "ref", local, tag="ref")
    assert ref["status"] == "complete" and ref["complete"] == 4 and not ref["failures"]
    assert calls == [False, False, True]  # every 2 records, then final

    part = gen.run(rows, tmp_path / "res", local, tag="p1", limit=2, fail_ids=["EV00002"])
    assert part["status"] == "incomplete" and part["failures"] == ["EV00002"]
    assert (tmp_path / "res" / "failures" / "EV00002.json").exists()
    assert "EV00002" in (tmp_path / "res" / "failures.csv").read_text(encoding="utf-8")
    done = gen.run(rows, tmp_path / "res", local, tag="p2")
    assert done["status"] == "complete" and done["resumed_from_existing_records"] == 1
    assert not list((tmp_path / "res" / "failures").iterdir())
    for row in rows:
        a = read_json(tmp_path / "ref" / "records" / f"{row['sentence_id']}.json")
        b = read_json(tmp_path / "res" / "records" / f"{row['sentence_id']}.json")
        assert strip(a) == strip(b)

    other = dict(local, signature="f" * 64)
    with pytest.raises(RuntimeError):
        gen.run(rows, tmp_path / "res", other, tag="p3")


def test_consolidated_csv_order_and_counts():
    import csv

    rows = list(csv.DictReader((EXP / "outputs/values/smoke/evaluation/sentence_level.csv").open(encoding="utf-8")))
    ids = read_json(EXP / "config" / "smoke_set.json")["ids"]
    assert len(rows) == len(ids) * 2 * 4
    assert [r["sentence_id"] for r in rows[::8]] == ids
    assert {r["variant"] for r in rows} == set(gen.VARIANTS)
