"""No authoritative TRDP1 script, snapshot or SHAP source changed since Prompt 01 froze SOURCE_MANIFEST.json."""

from pathlib import Path

from p01_paths import ROOT, SNAPSHOT_DIR, TRDP1_DIR, TRDP1_SCRIPTS, is_read_only, read_json, sha256_file

MANIFEST = read_json(ROOT / "SOURCE_MANIFEST.json")


def test_trdp1_scripts_and_snapshots_unchanged():
    for key, path in TRDP1_SCRIPTS.items():
        frozen = MANIFEST["rfem_sources"]["authoritative_scripts"][key]["sha256"]
        assert sha256_file(path) == frozen, path
        assert sha256_file(SNAPSHOT_DIR / path.name) == frozen
        assert is_read_only(SNAPSHOT_DIR / path.name)
    assert sha256_file(TRDP1_DIR / "context.md") == MANIFEST["rfem_sources"]["context_document"]["sha256"]


def test_no_import_side_effects_in_snapshot_dir():
    names = {p.name for p in SNAPSHOT_DIR.iterdir()}
    assert names == {"rfem_pipeline.py", "rfem_clip_pipeline.py", "rfem_clip_vision_pipeline.py",
                     "SHA256SUMS", "snapshot_manifest.json"}, names


def test_metric_sources_unchanged():
    changed = []
    for group in MANIFEST["metric_implementations"].values():
        for entry in list(group.get("src", {}).values()) + [v for v in group.values() if isinstance(v, dict) and "path" in v]:
            if entry.get("exists") and sha256_file(Path(entry["path"])) != entry["sha256"]:
                changed.append(entry["path"])
    assert not changed, changed
