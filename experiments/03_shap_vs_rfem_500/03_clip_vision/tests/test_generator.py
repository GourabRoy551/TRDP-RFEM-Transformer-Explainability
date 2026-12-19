"""CLIP Vision generator: locked settings, manifest inputs, record contents, hash validation, resume/checkpoints."""

import copy

import numpy as np
import pytest

import generate as gen
from conftest import EXP
from p01_paths import read_json, sha256_file

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def strip(record):
    record = copy.deepcopy(record)
    for key in gen.VOLATILE_KEYS:
        record.pop(key, None)
    return record


def test_settings_are_locked(settings):
    assert settings["baseline_mode"] == "literal_trdp1"
    assert settings["primary_filter_behavior"] == "value_preserving"
    assert settings["stats_region"] == "full_matrix"
    assert settings["k_values"] == [0.0, 0.3, 0.5, 1.0]
    assert settings["model"]["name_or_path"] == "openai/clip-vit-base-patch32" and settings["model"]["local_files_only"]
    assert "prepare_model_input" in settings["preprocessing"]
    assert gen.load_settings("cpu")["signature"] == settings["signature"]


def test_manifest_rows_exact_order_and_hashes():
    rows = gen.image_rows()
    assert len(rows) == 500 and [r["row_index"] for r in rows] == list(range(500))
    assert rows[0]["image_id"] == "COCO_000000177489" and rows[1]["image_id"] == "COCO_000000139260"
    for row in rows[::50]:
        assert sha256_file(gen.Path(row["path"])) == row["sha256"]
    subset = gen.image_rows(["COCO_000000139260", "COCO_000000177489"])
    assert [r["image_id"] for r in subset] == ["COCO_000000177489", "COCO_000000139260"]
    with pytest.raises(KeyError):
        gen.image_rows(["I1"])


def test_record_contents(models, settings):
    row = gen.image_rows(["COCO_000000298251"])[0]  # 640x159 panorama
    rec = gen.build_record(row, models, settings)
    pre = rec["preprocessing"]
    assert rec["sha256_verified_before_inference"] and pre["model_input_shape"] == [224, 224, 3]
    assert pre["pixel_values_shape"] == [1, 3, 224, 224] and pre["original_size"] == [640, 159]
    left, top, right, bottom = pre["crop_box_original"]
    resized_long = int(224 * 640 / 159)  # CLIPImageProcessor truncates the resized long side (901 px)
    assert abs((right - left) - 224 * 640 / resized_long) < 1e-9 and top == 0.0 and abs(bottom - 159) < 1e-9
    assert (rec["attention"]["layers"], rec["attention"]["heads"], rec["attention"]["tokens"]) == (12, 12, 50)
    assert len(rec["patch_geometry"]) == 49 and len(rec["rfem"]["head_weights"]) == 12
    block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
    assert sorted(block) == K_KEYS
    for key in K_KEYS:
        e = block[key]
        values = np.asarray(e["patch_values"])
        assert values.shape == (49,) and np.isfinite(values).all()
        assert np.array_equal(np.asarray(e["patch_grid"]).reshape(-1), values)
        assert e["ranking"] == sorted(range(49), key=lambda i: (-values[i], i))
        assert e["is_empty"] == bool(np.all(values == 0)) and e["ranking_is_meaningful"] is (not e["is_empty"])
        assert 0.0 <= e["cls_sink_mass_fraction"] <= 1.0


def test_hash_mismatch_and_missing_file_fail(models, settings):
    row = gen.image_rows(["COCO_000000177489"])[0]
    with pytest.raises(gen.RecordError, match="SHA-256"):
        gen.build_record(dict(row, sha256="0" * 64), models, settings)
    with pytest.raises(gen.RecordError, match="missing"):
        gen.build_record(dict(row, path=str(EXP / "nope.jpg")), models, settings)


def test_run_resume_failures_and_checkpoints(tmp_path, settings, models, monkeypatch):
    rows = gen.image_rows()[:4]
    calls = []
    original = gen.checkpoint
    monkeypatch.setattr(gen, "checkpoint", lambda *a, **k: calls.append(k.get("final")) or original(*a, **k))
    local = dict(settings, checkpoint_interval=2)
    ref = gen.run(rows, tmp_path / "ref", local, tag="ref", models=models)
    assert ref["status"] == "complete" and ref["complete"] == 4 and calls == [False, False, True]
    part = gen.run(rows, tmp_path / "res", local, tag="p1", limit=2, fail_ids=[rows[1]["image_id"]], models=models)
    assert part["status"] == "incomplete" and part["failures"] == [rows[1]["image_id"]]
    done = gen.run(rows, tmp_path / "res", local, tag="p2", models=models)
    assert done["status"] == "complete" and done["resumed_from_existing_records"] == 1
    for row in rows:
        a = read_json(tmp_path / "ref" / "records" / f"{row['image_id']}.json")
        b = read_json(tmp_path / "res" / "records" / f"{row['image_id']}.json")
        assert strip(a) == strip(b)
    assert len((tmp_path / "ref" / "patch_level.csv").read_text(encoding="utf-8").splitlines()) == 1 + 4 * 4 * 49
    with pytest.raises(RuntimeError):
        gen.run(rows, tmp_path / "res", dict(local, signature="f" * 64), tag="p3", models=models)
