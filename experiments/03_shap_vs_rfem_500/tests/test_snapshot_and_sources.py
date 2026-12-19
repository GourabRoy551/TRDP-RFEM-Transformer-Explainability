from pathlib import Path

import pytest

from p01_paths import SNAPSHOT_DIR, TRDP1_SCRIPTS, is_read_only, read_json, sha256_file


@pytest.mark.parametrize("key", sorted(TRDP1_SCRIPTS))
def test_snapshot_matches_authoritative_script(key, source_manifest):
    source = TRDP1_SCRIPTS[key]
    snapshot = SNAPSHOT_DIR / source.name
    frozen = source_manifest["rfem_sources"]["authoritative_scripts"][key]["sha256"]
    assert sha256_file(source) == frozen, f"authoritative TRDP1 script changed: {source}"
    assert sha256_file(snapshot) == frozen
    assert is_read_only(snapshot)


def test_sha256sums_file():
    sums = SNAPSHOT_DIR / "SHA256SUMS"
    assert is_read_only(sums)
    lines = sums.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    for line in lines:
        digest, name = line.split("  ", 1)
        assert sha256_file(SNAPSHOT_DIR / name) == digest
    manifest = read_json(SNAPSHOT_DIR / "snapshot_manifest.json")
    assert set(manifest["files"]) == {p.name for p in TRDP1_SCRIPTS.values()}


def _hashed_entries(node, trail=()):
    if isinstance(node, dict):
        if "sha256" in node and "path" in node:
            yield trail, node
        for key, value in node.items():
            yield from _hashed_entries(value, trail + (key,))


def test_every_manifest_file_unchanged(source_manifest):
    entries = list(_hashed_entries(source_manifest))
    assert len(entries) > 60
    changed = [(".".join(t), e["path"]) for t, e in entries if sha256_file(Path(e["path"])) != e["sha256"]]
    assert not changed, changed


def test_manifest_has_no_missing_files(source_manifest):
    missing = []

    def walk(node, trail=()):
        if isinstance(node, dict):
            if node.get("exists") is False:
                missing.append(".".join(trail))
            for key, value in node.items():
                walk(value, trail + (key,))

    walk(source_manifest)
    assert not missing, missing


def test_model_identifiers(source_manifest):
    models = source_manifest["models"]
    assert models["bert"]["name_or_path"] == "textattack/bert-base-uncased-SST-2"
    assert models["clip"]["name_or_path"] == "openai/clip-vit-base-patch32"
    for model in models.values():
        assert len(model["resolved_revision"]) == 40
        assert "pytorch_model.bin" in model["snapshot_files"]
