"""CLIP Text generator: locked settings, record contents, causal invariants, resume/checkpoint/failure behavior."""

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
    assert settings["primary_filter_behavior"] == "value_preserving_causal"
    assert settings["stats_region"] == "causal_lower_triangle_including_diagonal"
    assert settings["k_values"] == [0.0, 0.3, 0.5, 1.0]
    assert settings["model"]["name_or_path"] == "openai/clip-vit-base-patch32"
    assert settings["scorer"]["prompt_family"] == "balanced_diverse_ensemble"
    assert settings["device"] == "cpu" and settings["checkpoint_interval"] == 25
    assert gen.load_settings("cpu")["signature"] == settings["signature"]


def test_inputs_and_regression_set():
    rows = gen.evaluation_rows()
    assert len(rows) == 500 and [r["row_index"] for r in rows] == list(range(500))
    reg = gen.regression_rows()
    assert [r["sentence_id"] for r in reg] == [f"S{i}" for i in range(1, 11)]
    smoke = read_json(EXP / "config" / "smoke_set.json")
    bert = read_json(EXP.parent / "bert_rfem_500" / "config" / "smoke_set.json")
    assert smoke["ids"] == bert["ids"]


def test_record_contents_and_causal_invariants(models, settings):
    row = gen.evaluation_rows(["EV00022"])[0]
    rec = gen.build_record(row, models, settings)
    T = rec["attention"]["T"]
    assert (rec["attention"]["layers"], rec["attention"]["heads"]) == (12, 8)
    assert rec["tokens"][0] == "<|startoftext|>" and rec["tokens"][-1] == "<|endoftext|>"
    assert rec["eos"]["eos_pos"] == T - 1 and rec["eos"]["padding_removed"] == 77 - T and all(rec["eos"]["checks"].values())
    assert rec["attention"]["upper_triangle_max_abs"] == 0.0 and rec["attention"]["rollout_upper_triangle_max_abs"] == 0.0
    assert rec["rfem"]["head_weights"] == [1.0] * 8  # BOS row of a causal rollout is e_0
    block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
    assert sorted(block) == K_KEYS
    for key in K_KEYS:
        e = block[key]
        assert len(e["token_scores"]) == T and len(e["thresholds"]) == 8
        assert e["lower_triangle_entries"] == T * (T + 1) // 2
        assert e["upper_triangle_max_abs"] == {"filtered": 0.0, "aggregated": 0.0}
        assert e["ranking_is_meaningful"] is (not e["is_empty"])
        total = sum(e["token_scores"])
        assert e["bos_sink_mass_fraction"] == (e["token_scores"][0] / total if total > 0 else 0.0)
    mo = rec["model_output"]
    assert mo["margin"] == mo["pos_similarity"] - mo["neg_similarity"]
    assert mo["prediction"] == ("POS" if mo["margin"] > 0 else "NEG")


def test_eos_check_rejects_inconsistent_length(models):
    row = dict(gen.evaluation_rows(["EV00001"])[0], clip_bpe_token_count="3")
    with pytest.raises(gen.RecordError):
        gen.eos_checks(models["tokenizer"], row["text"], row, 18)


def test_run_resume_failures_and_checkpoints(tmp_path, settings, models, monkeypatch):
    rows = gen.evaluation_rows(["EV00001", "EV00002", "EV00003", "EV00298"])
    calls = []
    original = gen.checkpoint
    monkeypatch.setattr(gen, "checkpoint", lambda *a, **k: calls.append(k.get("final")) or original(*a, **k))
    local = dict(settings, checkpoint_interval=2)
    ref = gen.run(rows, tmp_path / "ref", local, tag="ref", models=models)
    assert ref["status"] == "complete" and ref["complete"] == 4
    assert calls == [False, False, True]
    part = gen.run(rows, tmp_path / "res", local, tag="p1", limit=2, fail_ids=["EV00002"], models=models)
    assert part["status"] == "incomplete" and part["failures"] == ["EV00002"]
    done = gen.run(rows, tmp_path / "res", local, tag="p2", models=models)
    assert done["status"] == "complete" and done["resumed_from_existing_records"] == 1
    assert not list((tmp_path / "res" / "failures").iterdir())
    for row in rows:
        a = read_json(tmp_path / "ref" / "records" / f"{row['sentence_id']}.json")
        b = read_json(tmp_path / "res" / "records" / f"{row['sentence_id']}.json")
        assert strip(a) == strip(b)
    with pytest.raises(RuntimeError):
        gen.run(rows, tmp_path / "res", dict(local, signature="f" * 64), tag="p3", models=models)
