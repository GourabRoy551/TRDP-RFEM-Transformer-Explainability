"""Extended checks of the locked metric definitions on the real 7x7 / 224 px geometry (synthetic inputs).

Ranking, ties, deletion / insertion sequences, trapezoidal AUC over k/49, AOPC patch counts,
15 px and strict 0 px pointing hits, crop clipping, and the patch-centre coordinate mapping.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pointing_geometry import patch_centre
from vision_metrics import aopc, clip_box, curve_auc, deletion_images, fraction_count, insertion_images, pointing_hit, rank_patches

GRID, PATCH, N = (7, 7), 32, 49


def brute_force_ranking(grid: np.ndarray) -> list[int]:
    flat = np.asarray(grid, dtype=float).reshape(-1)
    return sorted(range(flat.size), key=lambda i: (-abs(flat[i]), i))


# ------------------------------------------------------------------ ranking and ties

def test_exact_ranking_matches_brute_force_on_random_signed_grids():
    rng = np.random.default_rng(0)
    for _ in range(200):
        grid = rng.normal(size=GRID)
        assert rank_patches(grid) == brute_force_ranking(grid)


def test_ranking_uses_absolute_value_not_sign():
    grid = np.zeros(GRID)
    grid.flat[10], grid.flat[3], grid.flat[40] = -0.9, 0.5, 0.7
    assert rank_patches(grid)[:3] == [10, 40, 3]


def test_ties_are_broken_by_patch_index():
    assert rank_patches(np.full(GRID, 0.25)) == list(range(N))          # all equal -> index order
    grid = np.zeros(GRID)
    grid.flat[[30, 4, 17]] = [0.4, -0.4, 0.4]                           # |value| ties with mixed signs
    assert rank_patches(grid)[:3] == [4, 17, 30]
    rng = np.random.default_rng(1)
    coarse = np.round(rng.normal(size=GRID), 1)                          # many ties
    assert rank_patches(coarse) == brute_force_ranking(coarse)


# ------------------------------------------------------------------ perturbation sequences

@pytest.fixture(scope="module")
def sequences():
    rng = np.random.default_rng(2)
    image = rng.random((224, 224, 3)).astype(np.float32) + 2.0             # values in [2, 3)
    blurred = rng.random((224, 224, 3)).astype(np.float32) - 2.0           # values in [-2, -1): disjoint
    order = rank_patches(rng.normal(size=GRID))
    return image, blurred, order, deletion_images(image, blurred, order, GRID, PATCH), insertion_images(image, blurred, order, GRID, PATCH)


def blurred_patches(sample: np.ndarray, blurred: np.ndarray) -> set[int]:
    removed = set()
    for index in range(N):
        r, c = divmod(index, 7)
        block = sample[r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH]
        if np.array_equal(block, blurred[r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH]):
            removed.add(index)
    return removed


def test_deletion_sequence_k0_to_49(sequences):
    image, blurred, order, deletion, _ = sequences
    assert deletion.shape == (50, 224, 224, 3)
    np.testing.assert_array_equal(deletion[0], image)
    np.testing.assert_array_equal(deletion[49], blurred)
    for k in range(50):
        assert blurred_patches(deletion[k], blurred) == set(order[:k])     # exactly the top-k patches blurred


def test_insertion_sequence_k0_to_49(sequences):
    image, blurred, order, deletion, insertion = sequences
    assert insertion.shape == (50, 224, 224, 3)
    np.testing.assert_array_equal(insertion[0], blurred)
    np.testing.assert_array_equal(insertion[49], image)
    for k in range(50):
        assert blurred_patches(insertion[k], blurred) == set(range(N)) - set(order[:k])   # top-k restored
        np.testing.assert_array_equal(np.where(deletion[k] < 0, insertion[k], deletion[k]), image)


# ------------------------------------------------------------------ AUC and AOPC

def test_auc_is_trapezoid_over_k_over_49():
    rng = np.random.default_rng(3)
    scores = np.sort(rng.random(50))[::-1]
    x = np.arange(50) / 49
    assert curve_auc(scores) == pytest.approx(float(np.trapezoid(scores, x)), abs=1e-14)
    manual = sum((scores[k] + scores[k + 1]) / 2 / 49 for k in range(49))
    assert curve_auc(scores) == pytest.approx(manual, abs=1e-14)
    assert curve_auc(np.ones(50)) == pytest.approx(1.0)
    assert curve_auc(np.linspace(1.0, 0.0, 50)) == pytest.approx(0.5)


def test_aopc_patch_counts_and_drops():
    assert [fraction_count(f, N) for f in (0.1, 0.2, 0.3, 0.5)] == [5, 10, 15, 25]
    assert [max(1, math.ceil(f * N)) for f in (0.1, 0.2, 0.3, 0.5)] == [5, 10, 15, 25]
    deletion = 1.0 - 0.01 * np.arange(50) ** 1.5
    value, drops = aopc(1.0, deletion, [0.1, 0.2, 0.3, 0.5])
    assert drops == pytest.approx([1.0 - deletion[k] for k in (5, 10, 15, 25)])
    assert value == pytest.approx(np.mean(drops))


# ------------------------------------------------------------------ pointing

def test_pointing_hit_15px_tolerance_boundaries():
    box = [(100.0, 100.0, 200.0, 200.0)]
    assert pointing_hit((215.0, 150.0), box, 15.0)            # exactly 15 px outside: hit
    assert pointing_hit((85.0, 85.0), box, 15.0)              # corner, 15 px on both axes: hit
    assert not pointing_hit((215.01, 150.0), box, 15.0)
    assert not pointing_hit((150.0, 84.99), box, 15.0)


def test_strict_pointing_hit_zero_tolerance():
    box = [(100.0, 100.0, 200.0, 200.0)]
    assert pointing_hit((200.0, 100.0), box, 0.0)             # on the edge counts
    assert pointing_hit((150.0, 150.0), box, 0.0)
    assert not pointing_hit((200.01, 150.0), box, 0.0)
    assert not pointing_hit((210.0, 150.0), box, 0.0)         # a 15 px hit that is a strict miss
    assert pointing_hit((210.0, 150.0), box, 15.0)


def test_any_box_counts_and_boxes_are_clipped_to_the_crop():
    crop = (80.0, 0.0, 560.0, 480.0)                          # 640x480 image
    boxes = [clip_box(b, crop) for b in [(0.0, 10.0, 70.0, 90.0), (500.0, 10.0, 640.0, 90.0)]]
    assert boxes[0] is None                                   # entirely outside the crop: dropped
    assert boxes[1] == (500.0, 10.0, 560.0, 90.0)
    visible = [b for b in boxes if b is not None]
    assert pointing_hit((570.0, 50.0), visible, 15.0)         # within 15 px of the clipped edge
    assert not pointing_hit((580.0, 50.0), visible, 15.0)     # inside the unclipped box but > 15 px from the crop


# ------------------------------------------------------------------ coordinate mapping

def test_patch_centre_mapping():
    crop_wide = (80.0, 0.0, 560.0, 480.0)                     # 640x480 -> scale 480/224
    (row, col), centre, point = patch_centre(0, GRID, PATCH, crop_wide)
    assert (row, col) == (0, 0) and centre == (16.0, 16.0)
    assert point == pytest.approx((80.0 + 16 * 480 / 224, 16 * 480 / 224))
    (row, col), centre, point = patch_centre(48, GRID, PATCH, crop_wide)
    assert (row, col) == (6, 6) and centre == (208.0, 208.0)
    assert point == pytest.approx((80.0 + 208 * 480 / 224, 208 * 480 / 224))
    (row, col), centre, point = patch_centre(10, GRID, PATCH, (0.0, 42.59, 414.0, 457.41))   # portrait crop
    assert (row, col) == (1, 3) and centre == (112.0, 48.0)
    assert point == pytest.approx((112 * 414 / 224, 42.59 + 48 * (457.41 - 42.59) / 224))


def test_patch_centre_matches_reference_inline_arithmetic_bit_for_bit():
    rng = np.random.default_rng(4)
    for _ in range(500):
        index = int(rng.integers(0, N))
        left, top = rng.uniform(0, 200, size=2)
        crop = [left, top, left + rng.uniform(100, 600), top + rng.uniform(100, 600)]
        top_row, top_col = divmod(index, GRID[1])                                   # reference run_vision_metrics.main
        centre_x, centre_y = (top_col + 0.5) * PATCH, (top_row + 0.5) * PATCH
        l, t, r, b = crop
        side = GRID[0] * PATCH
        expected = (l + centre_x * (r - l) / side, t + centre_y * (b - t) / side)
        assert patch_centre(index, GRID, PATCH, crop) == ((top_row, top_col), (centre_x, centre_y), expected)
