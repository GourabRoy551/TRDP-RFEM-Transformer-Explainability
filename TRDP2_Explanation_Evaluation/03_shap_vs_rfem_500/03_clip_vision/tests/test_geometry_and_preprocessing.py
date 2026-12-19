"""Patch-index geometry, ViT token order and SHAP-identical preprocessing."""

import numpy as np
import torch

import generate as gen
import smoke_check as sc
from model_wrapper import load_rgb, prepare_model_input
from pointing_geometry import patch_centre


def test_vit_token_order_is_row_major(models):
    result = sc.token_order_check(models)
    assert result["passed"], result


def test_marker_lands_in_mapped_patch(models):
    result = sc.marker_mapping_check(models)
    assert result["passed"] and result["cases"] == 24, result["mismatches"]


def test_patch_geometry_matches_shap_mapping():
    crop = (79.19732441471572, 0.0, 558.6622073578595, 478.0)
    geometry = gen.patch_geometry(crop)
    assert [g["index"] for g in geometry] == list(range(49))
    for g in geometry:
        (r, c), centre, point = patch_centre(g["index"], (7, 7), 32, crop)
        assert (g["row"], g["col"]) == (r, c) == divmod(g["index"], 7)
        assert g["input_centre"] == list(centre) and g["original_centre"] == list(point)
        assert g["input_box"] == [c * 32, r * 32, (c + 1) * 32, (r + 1) * 32]
    assert geometry[0]["original_centre"][0] > crop[0] and geometry[48]["original_centre"][0] < crop[2]


def test_pixel_path_equals_shap_wrapper(models):
    result = sc.shap_input_parity(gen.image_rows()[:3], models)
    assert result["passed"], result


def test_shap_and_trdp1_normalization_nearly_identical(models):
    row = gen.image_rows()[0]
    pil = load_rgb(row["path"])
    p_shap = gen.shap_pixel_values(prepare_model_input(pil, models["processor"]), models["normalizer"])
    p_trdp1 = models["processor"](images=pil, return_tensors="pt")["pixel_values"]
    assert p_shap.shape == p_trdp1.shape == (1, 3, 224, 224)
    assert float((p_shap - p_trdp1).abs().max()) < 1e-6


def test_model_input_is_exact_crop(models):
    row = gen.image_rows(["COCO_000000505573"])[0]  # portrait 359x640
    hwc = prepare_model_input(load_rgb(row["path"]), models["processor"])
    assert hwc.shape == (224, 224, 3) and hwc.dtype == np.float32 and 0 <= hwc.min() and hwc.max() <= 1
    crop = gen.crop_box_in_original(359, 640, models["processor"])
    assert crop[0] == 0.0 and abs(crop[2] - 359) < 1e-9 and abs((crop[3] - crop[1]) - 359) < 1.0
