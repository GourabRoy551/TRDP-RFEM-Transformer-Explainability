"""Frozen paths and hashing helpers shared by the Prompt 01 freeze, environment and test code."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # rfem_500_experiments/
TRDP2 = ROOT.parent

RFEM_PYTHON = Path(r"__RFEM_PYTHON__")
BASELINE_MODE = "literal_trdp1"
K_VALUES = [0.0, 0.3, 0.5, 1.0]

TRDP1_DIR = Path(r"__TRDP1__")
TRDP1_SCRIPTS = {
    "bert": TRDP1_DIR / "rfem_pipeline.py",
    "clip_text": TRDP1_DIR / "rfem_clip_pipeline.py",
    "clip_vision": TRDP1_DIR / "rfem_clip_vision_pipeline.py",
}
TRDP1_CONTEXT = TRDP1_DIR / "context.md"
SNAPSHOT_DIR = ROOT / "references" / "trdp1_snapshot"

TEXT_SHAP_DIR = TRDP2 / "bert_clip_partition_shap_500"
TEXT_METRICS_DIR = TRDP2 / "bert_clip_shap_faithfulness_metrics"
VISION_SHAP_DIR = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500"
VISION_METRICS_DIR = TRDP2 / "clip_vision_shap_500_coco" / "clip_vision_shap_500_metrics"

EVALUATION_CSV = TEXT_SHAP_DIR / "data" / "evaluation_500.csv"
IMAGES_CSV = VISION_SHAP_DIR / "data" / "images.csv"
IMAGES_BASE = VISION_SHAP_DIR  # images.csv paths ("data/images/...") are relative to this folder

EXPECTED_SENTENCE_ORDER_SHA256 = "d613c2281938796c2e699194d6331104a3ebf73b7a1415de2222c5206a02aa65"
EXPECTED_EVALUATION_SHA256 = "61163db6cef66452b90b74cbe0c20b40bd62acf78f3d27d41e7298b630cd25ac"
EXPECTED_IMAGES_CSV_SHA256 = "114e2d9cf13b8ec3b418d357b2193779c5ed968443e6fc4f8fff8c874c916c19"

SST_DIR = Path(r"__SST2__")

EXPERIMENTS = {
    "bert": ROOT / "bert_rfem_500",
    "clip_text": ROOT / "clip_text_rfem_500",
    "clip_vision": ROOT / "clip_vision_rfem_500",
}
EXPERIMENT_SUBDIRS = [
    "config", "data", "src", "tests", "checkpoints",
    "outputs/values", "outputs/metrics", "outputs/plots", "outputs/logs", "reports",
]

MODELS = {
    "bert": {"name_or_path": "textattack/bert-base-uncased-SST-2"},
    "clip": {"name_or_path": "openai/clip-vit-base-patch32"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload) -> None:
    """Atomic JSON write (temp file + replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def is_read_only(path: Path) -> bool:
    return not os.access(path, os.W_OK)
