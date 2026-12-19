"""SHAP whole-word units for text RFEM (BERT WordPiece or CLIP BPE): the completed SHAP experiment's segmentation and token-to-unit rule.

The unit segmentation is imported (read-only) from the SHAP project's ``whole_word_masker.py`` after checking its
SHA-256 against SOURCE_MANIFEST.json. ``map_token_indices`` reproduces ``map_tokens_to_units`` exactly (character
offsets of the add_special_tokens=False encoding; a token goes to the FIRST unit it overlaps) but returns token
indices so RFEM subword scores can be summed per unit.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]  # rfem_500_experiments/
sys.path.insert(0, str(ROOT / "shared" / "src"))  # noqa: E402

from p01_paths import TEXT_SHAP_DIR, read_json, sha256_file  # noqa: E402

MASKER_PATH = TEXT_SHAP_DIR / "src" / "whole_word_masker.py"


@lru_cache(maxsize=1)
def shap_masker_module():
    frozen = read_json(ROOT / "SOURCE_MANIFEST.json")["metric_implementations"]["text_shap_experiment"]["src"]
    expected = frozen["whole_word_masker.py"]["sha256"]
    actual = sha256_file(MASKER_PATH)
    if actual != expected:
        raise RuntimeError(f"{MASKER_PATH} changed since Prompt 01 ({actual} != {expected})")
    spec = importlib.util.spec_from_file_location("shap_whole_word_masker", MASKER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def split_units(text: str):
    return shap_masker_module().split_word_units(text)


def masker_version() -> str:
    return shap_masker_module().MASKER_VERSION


def map_token_indices(tokenizer: Any, text: str, units: Sequence[Any]) -> dict:
    """Internal (non-special) token index -> unit index, using the SHAP overlap rule."""
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    unit_of_token, spanning = [], 0
    for start, end in encoded["offset_mapping"]:
        overlaps = [u.index for u in units if max(start, u.start) < min(end, u.end)]
        spanning += int(len(overlaps) > 1)
        unit_of_token.append(overlaps[0] if overlaps else -1)
    tokens_per_unit = [[] for _ in units]
    for token, unit in zip(tokens, unit_of_token):
        if unit >= 0:
            tokens_per_unit[unit].append(str(token))
    return {
        "internal_tokens": [str(t) for t in tokens],
        "internal_input_ids": list(encoded["input_ids"]),
        "internal_offsets": [list(map(int, o)) for o in encoded["offset_mapping"]],
        "unit_of_internal_token": unit_of_token,
        "tokens_per_unit": tokens_per_unit,
        "unassigned_tokens": sum(u < 0 for u in unit_of_token),
        "tokens_spanning_multiple_units": spanning,
        "units_without_tokens": [i for i, pieces in enumerate(tokens_per_unit) if not pieces],
    }


def word_scores_from_tokens(token_scores: Sequence[float], unit_of_full_token: Sequence[int], n_units: int) -> list[float]:
    """Sum subword scores within each unit (special tokens carry unit -1 and are dropped)."""
    totals = [0.0] * n_units
    for score, unit in zip(token_scores, unit_of_full_token):
        if unit >= 0:
            totals[unit] += float(score)
    return totals
