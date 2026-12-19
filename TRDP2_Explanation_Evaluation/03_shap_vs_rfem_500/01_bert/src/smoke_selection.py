"""Deterministic smoke-set selection from the frozen 500 sentences (shared with the CLIP Text smoke in Prompt 05).

Each criterion scans the manifest in order and takes the best row not already chosen (ties -> earliest row), so the
set is reproducible and covers both labels, short and long inputs, subwords, punctuation/clitics and contrast.
"""

from __future__ import annotations

import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))

from p01_paths import read_json, sha256_file, utc_now, write_json  # noqa: E402
from word_units import map_token_indices, split_units  # noqa: E402

CONTRAST = read_json(ROOT.parent / "bert_clip_partition_shap_500" / "config.json")[
    "representative_selection"]["contrast_markers"]


def row_stats(row: dict, tokenizer) -> dict:
    units = split_units(row["text"])
    mapping = map_token_indices(tokenizer, row["text"], units)
    content_words = [u.text.lower() for u in units if u.is_content]
    return {
        "sentence_id": row["sentence_id"], "row_index": row["row_index"], "gold_label": row["gold_label"],
        "n_content": len(content_words),
        "n_multi_piece": sum(len(p) > 1 for p in mapping["tokens_per_unit"]),
        "n_punct": sum(not u.is_content for u in units),
        "has_clitic": any(u.kind == "clitic_merged" for u in units),
        "contrast_markers": sorted(set(content_words) & set(CONTRAST)),
        "n_tokens": len(mapping["internal_tokens"]) + 2,
    }


CRITERIA = [
    ("first_manifest_row", lambda s: True, lambda s: -s["row_index"]),
    ("shortest_neg", lambda s: s["gold_label"] == "NEG", lambda s: -s["n_content"]),
    ("longest_pos", lambda s: s["gold_label"] == "POS", lambda s: s["n_content"]),
    ("most_subword_units", lambda s: True, lambda s: s["n_multi_piece"]),
    ("most_punctuation_with_clitic", lambda s: s["has_clitic"], lambda s: s["n_punct"]),
    ("contrastive_but", lambda s: "but" in s["contrast_markers"], lambda s: -s["row_index"]),
]


def select(rows: list[dict], tokenizer) -> dict:
    stats = [row_stats(row, tokenizer) for row in rows]
    chosen, picks = set(), []
    for name, eligible, key in CRITERIA:
        pool = [s for s in stats if eligible(s) and s["sentence_id"] not in chosen]
        best = max(pool, key=lambda s: (key(s), -s["row_index"]))
        chosen.add(best["sentence_id"])
        picks.append({"criterion": name, **best})
    order = sorted(picks, key=lambda p: p["row_index"])
    return {
        "purpose": "BERT/CLIP-Text smoke set drawn deterministically from the frozen evaluation_500.csv",
        "created_utc": utc_now(),
        "source": "data/evaluation_500.csv",
        "source_sha256": sha256_file(EXP / "data" / "evaluation_500.csv"),
        "contrast_markers": CONTRAST,
        "criteria": [c[0] for c in CRITERIA],
        "ids": [p["sentence_id"] for p in order],
        "picks": order,
        "labels_covered": sorted({p["gold_label"] for p in order}),
    }


def main() -> int:
    from attention_extraction import load_bert
    from generate import evaluation_rows

    tokenizer, _ = load_bert("cpu")
    selection = select(evaluation_rows(), tokenizer)
    path = EXP / "config" / "smoke_set.json"
    if path.exists():
        if read_json(path)["ids"] != selection["ids"]:
            raise RuntimeError("existing smoke_set.json disagrees with the deterministic selection")
        print(f"smoke set verified: {selection['ids']}")
        return 0
    write_json(path, selection)
    for pick in selection["picks"]:
        print(pick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
