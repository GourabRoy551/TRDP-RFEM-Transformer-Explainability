import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.dont_write_bytecode = True

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "shared" / "src"))
sys.path.insert(0, str(EXP / "src"))

import generate as gen  # noqa: E402  (also puts the SHAP src folder on sys.path)

SMOKE = EXP / "outputs" / "values" / "smoke"


@pytest.fixture(scope="session")
def settings():
    return gen.load_settings("cpu")


@pytest.fixture(scope="session")
def models(settings):
    return gen.load_models(settings)
