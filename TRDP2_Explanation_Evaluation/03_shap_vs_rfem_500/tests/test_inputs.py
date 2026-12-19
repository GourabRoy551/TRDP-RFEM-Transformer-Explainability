import csv

import pytest

from p01_paths import (
    EVALUATION_CSV, EXPECTED_EVALUATION_SHA256, EXPECTED_IMAGES_CSV_SHA256, EXPECTED_SENTENCE_ORDER_SHA256,
    EXPERIMENTS, IMAGES_CSV, is_read_only, read_json, sha256_file, sha256_text,
)
from freeze_inputs import validate_images, validate_sentences


@pytest.fixture(scope="module")
def sentence_validation():
    return validate_sentences(EVALUATION_CSV)


@pytest.fixture(scope="module")
def image_validation():
    return validate_images(IMAGES_CSV)


def test_sentence_manifest_all_checks(sentence_validation):
    failed = [k for k, v in sentence_validation["checks"].items() if not v]
    assert not failed, failed
    assert sentence_validation["rows"] == 500
    assert sentence_validation["unique_ids"] == 500
    assert sentence_validation["class_counts"] == {"NEG": 250, "POS": 250}


@pytest.mark.parametrize("key", ["bert", "clip_text"])
def test_text_local_copy_is_frozen(key):
    data = EXPERIMENTS[key] / "data"
    copy = data / "evaluation_500.csv"
    assert sha256_file(copy) == sha256_file(EVALUATION_CSV) == EXPECTED_EVALUATION_SHA256
    assert is_read_only(copy)
    manifest = read_json(data / "input_manifest.json")
    assert is_read_only(data / "input_manifest.json")
    assert manifest["sha256"] == EXPECTED_EVALUATION_SHA256
    assert manifest["rows"] == 500
    assert manifest["sentence_order_sha256"] == EXPECTED_SENTENCE_ORDER_SHA256
    with copy.open(encoding="utf-8", newline="") as stream:
        ids = [row["sentence_id"] for row in csv.DictReader(stream)]
    assert sha256_text("\n".join(ids)) == manifest["sentence_order_sha256"]
    assert ids[0] == manifest["first_id"] == "EV00001" and ids[-1] == manifest["last_id"] == "EV00500"


def test_image_manifest_all_checks(image_validation):
    summary, per_image = image_validation
    failed = [k for k, v in summary["checks"].items() if not v]
    assert not failed, failed
    assert summary["rows"] == summary["unique_ids"] == 500
    assert sum(item["sha256_verified"] for item in per_image) == 500


def test_vision_local_copy_is_frozen(image_validation):
    summary, per_image = image_validation
    data = EXPERIMENTS["clip_vision"] / "data"
    copy = data / "images.csv"
    assert sha256_file(copy) == sha256_file(IMAGES_CSV) == EXPECTED_IMAGES_CSV_SHA256
    assert is_read_only(copy) and is_read_only(data / "input_manifest.json")
    manifest = read_json(data / "input_manifest.json")
    assert manifest["rows"] == 500
    assert manifest["image_order_sha256"] == summary["image_order_sha256"]
    assert manifest["image_content_sha256"] == summary["image_content_sha256"]
    frozen = [(i["order"], i["image_id"], i["sha256"]) for i in manifest["images"]]
    current = [(i["order"], i["image_id"], i["sha256"]) for i in per_image]
    assert frozen == current, "image order or hashes differ from the frozen manifest"
