"""Paths and loaders shared by the Prompt 09 comparison scripts (read-only access to all experiments)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

COMP = Path(__file__).resolve().parents[1]
ROOT = COMP.parent
TRDP2 = ROOT.parent
sys.path.insert(0, str(ROOT / "shared" / "src"))

from p01_paths import read_json, sha256_file, sha256_text, utc_now, write_json  # noqa: E402,F401

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
TEXT_SHAP = TRDP2 / "bert_clip_partition_shap_500"
TEXT_SHAP_METRICS = TRDP2 / "bert_clip_shap_faithfulness_metrics"
VISION_SHAP = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500"
VISION_SHAP_METRICS = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500_metrics"
VISION_SHAP_VALUES = VISION_SHAP / "outputs" / "values" / "clip_vision_coco_500"
EXPERIMENTS = {"bert": ROOT / "bert_rfem_500", "clip_text": ROOT / "clip_text_rfem_500",
               "clip_vision": ROOT / "clip_vision_rfem_500"}
SHAP_TEXT_KEY = {"bert": "bert", "clip_text": "clip"}
TEXT_METRICS = [("comprehensiveness", "Comprehensiveness", "higher"), ("sufficiency", "Sufficiency", "lower"),
                ("deletion_aopc", "Deletion AOPC", "higher"), ("rationale_precision", "Rationale precision", "higher"),
                ("rationale_recall", "Rationale recall", "higher"), ("rationale_f1", "Rationale F1", "higher")]
VISION_METRICS = [("deletion_auc", "Deletion AUC", "lower"), ("insertion_auc", "Insertion AUC", "higher"),
                  ("aopc", "AOPC", "higher"), ("pointing_hit", "Pointing accuracy, 15 px", "higher"),
                  ("pointing_hit_strict", "Pointing accuracy, strict 0 px", "higher")]
MODEL_LABEL = {"bert": "BERT", "clip_text": "CLIP Text", "clip_vision": "CLIP Vision"}


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def frozen_text_ids() -> list[str]:
    return [r["sentence_id"] for r in read_csv(EXPERIMENTS["bert"] / "data" / "evaluation_500.csv")]


def frozen_image_ids() -> list[str]:
    return [r["image_id"] for r in read_csv(EXPERIMENTS["clip_vision"] / "data" / "images.csv")]
