import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SHARED = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHARED / "src"))
sys.path.insert(0, str(SHARED / "tests" / "fixtures"))

from core_validation import load_fixtures  # noqa: E402

FIXTURES = load_fixtures()
FIXTURE_IDS = [f"{meta['adapter']}_{meta['sample_id']}" for meta, _ in FIXTURES]


@pytest.fixture(scope="session")
def fixtures():
    return FIXTURES


def fixture_by_id(fixture_id: str):
    return FIXTURES[FIXTURE_IDS.index(fixture_id)]
