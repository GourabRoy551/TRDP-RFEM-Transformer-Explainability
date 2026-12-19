import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared" / "src"))

from p01_paths import SNAPSHOT_DIR, read_json  # noqa: E402


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def spec() -> dict:
    return read_json(ROOT / "SPEC_LOCK.json")


@pytest.fixture(scope="session")
def source_manifest() -> dict:
    return read_json(ROOT / "SOURCE_MANIFEST.json")


@pytest.fixture(scope="session")
def environment() -> dict:
    return read_json(ROOT / "ENVIRONMENT.json")


def load_snapshot_functions(script_name: str, names: list[str]) -> dict:
    """Exec selected top-level functions of a TRDP1 snapshot in isolation (no model load, no side effects)."""
    import numpy as np
    import torch

    source = (SNAPSHOT_DIR / script_name).read_text(encoding="utf-8")
    tree = ast.parse(source)
    namespace = {"torch": torch, "np": np}
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), script_name, "exec"), namespace)
            found.add(node.name)
    missing = set(names) - found
    assert not missing, f"{script_name} lacks {missing}"
    return {name: namespace[name] for name in names}


def snapshot_constant(script_name: str, name: str):
    tree = ast.parse((SNAPSHOT_DIR / script_name).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)
