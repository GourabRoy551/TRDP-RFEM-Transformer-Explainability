import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))

SMOKE = EXP / "outputs" / "values" / "smoke"


@pytest.fixture(scope="session")
def bert():
    import attention_extraction as ex

    return ex.load_bert("cpu")


@pytest.fixture(scope="session")
def settings():
    from generate import load_settings

    return load_settings("cpu")
