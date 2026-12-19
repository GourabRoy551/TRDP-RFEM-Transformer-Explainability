"""Map a 7x7 patch to its centre in model-input and original-image pixels.

This is the inline computation of the reference ``run_vision_metrics.main`` moved into a
function so it can be tested; the arithmetic (and its order) is unchanged:

  row, col  = divmod(index, cols)
  centre    = ((col + 0.5) * patch, (row + 0.5) * patch)            in the 224x224 input
  original  = left + cx * (right - left) / side, top + cy * (bottom - top) / side
with (left, top, right, bottom) the CLIP centre crop in original-image pixels and
side = rows * patch (224).
"""

from __future__ import annotations

from typing import Sequence


def patch_centre(index: int, grid_shape: tuple[int, int], patch_size: int,
                 crop: Sequence[float]) -> tuple[tuple[int, int], tuple[float, float], tuple[float, float]]:
    """Return ((row, col), centre in model input, centre in original-image pixels)."""
    top_row, top_col = divmod(index, grid_shape[1])
    centre_x, centre_y = (top_col + 0.5) * patch_size, (top_row + 0.5) * patch_size
    left, top_edge, right, bottom = crop
    side = grid_shape[0] * patch_size
    point = (left + centre_x * (right - left) / side, top_edge + centre_y * (bottom - top_edge) / side)
    return (top_row, top_col), (centre_x, centre_y), point
