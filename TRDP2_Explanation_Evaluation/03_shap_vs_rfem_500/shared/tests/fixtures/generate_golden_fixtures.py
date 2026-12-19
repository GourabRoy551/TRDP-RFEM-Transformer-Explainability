"""Generate golden RFEM fixtures by calling the authoritative TRDP1 functions themselves.

The read-only snapshots in references/trdp1_snapshot/ are copied to a throwaway folder under tmp/ and imported
from there with HF_HUB_OFFLINE=1, so their import-time side effects (model loading, figs_pdf*/ and
input_images/ creation) never touch the snapshot or the TRDP1 folder. No TRDP1 plotting function is called.

Run:
    & '__RFEM_PYTHON__' shared\\tests\\fixtures\\generate_golden_fixtures.py
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parent
ROOT = FIXTURE_DIR.parents[2]
sys.path.insert(0, str(ROOT / "shared" / "src"))

from p01_paths import SNAPSHOT_DIR, TRDP1_DIR, read_json, sha256_file, utc_now, write_json  # noqa: E402

K_VALUES = [0.0, 0.3, 0.5, 1.0]
TEXT_SAMPLES = [  # TRDP1 regression sentences (not part of the 500-row evaluation)
    ("S1", "The film is a beautiful and moving portrait of human resilience.", "POS"),
    ("S2", "This movie is an absolute waste of time and money.", "NEG"),
    ("S4", "A dull, tedious and completely forgettable experience.", "NEG"),
]
IMAGE_SAMPLES = ["I1", "I2"]
SCRIPTS = {"bert": "rfem_pipeline.py", "clip_text": "rfem_clip_pipeline.py",
           "clip_vision": "rfem_clip_vision_pipeline.py"}


def import_trdp1(adapter: str, workdir: Path):
    """Import a private copy of the snapshot script; stdout from model loading is discarded."""
    name = SCRIPTS[adapter]
    target = workdir / name
    shutil.copyfile(SNAPSHOT_DIR / name, target)
    spec = importlib.util.spec_from_file_location(f"trdp1_{adapter}_{os.getpid()}", target)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def to_np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def per_head_layer_norms(module, attentions, H: int) -> np.ndarray:
    """Normalized layer attention N_h^(l) for every head, via TRDP1's own debug_head capture."""
    norms = []
    for h in range(H):
        _, steps = module.rfem_per_head_rollout(attentions, debug_head=h)
        norms.append(np.stack([to_np(s["A_norm"]) for s in steps]))
    return np.stack(norms, axis=1)  # (L, H, T, T)


def k_stages(module, adapter: str, head_rollouts, tokens=None, eos_pos=None) -> dict:
    arrays, weights_seen = {}, None
    for i, k in enumerate(K_VALUES):
        if adapter == "clip_text":
            masks, means, stds, thr, _ = module.rfem_k_sigma_filter_causal(head_rollouts, k=k)
        else:
            masks, means, stds, thr = module.rfem_k_sigma_filter(head_rollouts, k=k)
        agg, weights = module.rfem_aggregate_heads_weighted(masks, head_rollouts)
        if weights_seen is not None:
            assert torch.equal(weights, weights_seen), "TRDP1 weights changed across K"
        weights_seen = weights
        arrays.update({f"k{i}_means": to_np(means), f"k{i}_stds": to_np(stds), f"k{i}_thresholds": to_np(thr),
                       f"k{i}_filtered": to_np(masks), f"k{i}_aggregated": to_np(agg)})
        if adapter == "bert":
            row, display, _ = module.rfem_extract_token_relevance(agg, tokens)
            arrays[f"k{i}_readout_row"], arrays[f"k{i}_display_values"] = to_np(row), to_np(display)
        elif adapter == "clip_text":
            row, display, _ = module.rfem_extract_token_relevance(agg, tokens, eos_pos)
            arrays[f"k{i}_readout_row"], arrays[f"k{i}_display_values"] = to_np(row), to_np(display)
        else:
            arrays[f"k{i}_readout_row"] = to_np(agg[0])
            arrays[f"k{i}_patch_grid"] = to_np(module.cls_row_to_patch_grid(agg[0]))
    arrays["weights"] = to_np(weights_seen)
    return arrays


def text_fixtures(adapter: str, module) -> list[dict]:
    records = []
    for sid, text, label in TEXT_SAMPLES:
        with contextlib.redirect_stdout(io.StringIO()):
            if adapter == "bert":
                tokens, _, logits, outputs = module.get_attentions(text)
                attentions, eos_pos, extra = outputs.attentions, None, {"logits": to_np(logits[0])}
            else:
                tokens, _, attentions, eos_pos, _ = module.get_attentions(text)
                extra = {}
            H = attentions[0].shape[1]
            rolled, _ = module.rfem_per_head_rollout(attentions, debug_head=0)
            arrays = {
                "raw_attentions": np.stack([to_np(a[0]) for a in attentions]),
                "layer_norms": per_head_layer_norms(module, attentions, H),
                "head_rollouts": to_np(rolled),
                "standard_rollout": to_np(module.attention_rollout(attentions)[0]),
                **extra,
                **k_stages(module, adapter, rolled, tokens=tokens, eos_pos=eos_pos),
            }
        records.append({"adapter": adapter, "sample_id": sid, "text": text, "label": label, "tokens": list(tokens),
                        "eos_pos": eos_pos, "arrays": arrays})
    return records


def vision_fixtures(module) -> list[dict]:
    records = []
    image_dir = TRDP1_DIR / "input_images" / "images"
    for sid in IMAGE_SAMPLES:
        path = image_dir / f"{sid}.jpg"
        with contextlib.redirect_stdout(io.StringIO()):
            pixel_values, _ = module.load_image_for_clip(path, module.processor)
            attentions = module.get_attentions(pixel_values)
            rolled, _ = module.rfem_per_head_rollout(attentions, debug_head=0)
            arrays = {
                "pixel_values": to_np(pixel_values),
                "raw_attentions": np.stack([to_np(a[0]) for a in attentions]),
                "layer_norms": per_head_layer_norms(module, attentions, attentions[0].shape[1]),
                "head_rollouts": to_np(rolled),
                "standard_rollout": to_np(module.attention_rollout(attentions)[0]),
                **k_stages(module, "clip_vision", rolled),
            }
        records.append({"adapter": "clip_vision", "sample_id": sid, "image_path": str(path),
                        "image_sha256": sha256_file(path), "arrays": arrays})
    return records


def generate(adapters=("bert", "clip_text", "clip_vision"), out_dir: Path = FIXTURE_DIR) -> list[dict]:
    """Run the TRDP1 functions and return fixture records (arrays + metadata); nothing is written here."""
    (ROOT / "tmp").mkdir(exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="trdp1_import_", dir=ROOT / "tmp"))
    torch.set_grad_enabled(False)
    records = []
    try:
        for adapter in adapters:
            module = import_trdp1(adapter, workdir)
            records += vision_fixtures(module) if adapter == "clip_vision" else text_fixtures(adapter, module)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return records


def main() -> int:
    snapshot_hashes = {name: sha256_file(SNAPSHOT_DIR / name) for name in SCRIPTS.values()}
    manifest = read_json(ROOT / "SOURCE_MANIFEST.json")
    frozen = {Path(e["path"]).name: e["sha256"] for e in manifest["rfem_sources"]["authoritative_scripts"].values()}
    assert snapshot_hashes == frozen, "snapshot differs from SOURCE_MANIFEST"

    records = generate()
    env = read_json(ROOT / "ENVIRONMENT.json")
    provenance = {
        "purpose": "Golden intermediate outputs of the authoritative TRDP1 RFEM functions (literal_trdp1).",
        "created_utc": utc_now(),
        "generator": "shared/tests/fixtures/generate_golden_fixtures.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "trdp1_snapshot_sha256": snapshot_hashes,
        "trdp1_functions_called": {
            "bert": ["get_attentions", "attention_rollout", "rfem_per_head_rollout", "rfem_k_sigma_filter",
                     "rfem_aggregate_heads_weighted", "rfem_extract_token_relevance"],
            "clip_text": ["get_attentions", "attention_rollout", "rfem_per_head_rollout",
                          "rfem_k_sigma_filter_causal", "rfem_aggregate_heads_weighted",
                          "rfem_extract_token_relevance"],
            "clip_vision": ["load_image_for_clip", "get_attentions", "attention_rollout", "rfem_per_head_rollout",
                            "rfem_k_sigma_filter", "rfem_aggregate_heads_weighted", "cls_row_to_patch_grid"],
        },
        "import_method": "snapshot copied to a temporary folder under tmp/ and imported with HF_HUB_OFFLINE=1",
        "device": "cpu", "dtype": "float32",
        "environment": {k: env["packages"][k] for k in ("torch", "transformers", "tokenizers", "numpy")},
        "model_revisions": {k: v["resolved_revision"] for k, v in manifest["models"].items()},
        "k_values": K_VALUES,
        "array_layout": {
            "raw_attentions": "(L, H, T, T) model attention, layer order of outputs.attentions",
            "layer_norms": "(L, H, T, T) row-normalized A + I from rfem_per_head_rollout debug capture",
            "head_rollouts": "(H, T, T)", "standard_rollout": "(T, T)", "weights": "(H,)",
            "k{i}_*": "stage outputs for k_values[i]: means, stds, thresholds (H,), filtered (H, T, T), "
                      "aggregated (T, T), readout_row (T,), display_values (text) or patch_grid (7, 7)",
        },
        "samples": [],
    }
    for record in records:
        name = f"{record['adapter']}_{record['sample_id']}.npz"
        path = FIXTURE_DIR / name
        if path.exists():
            os.chmod(path, 0o666)
        np.savez_compressed(path, **record["arrays"])
        meta = {k: v for k, v in record.items() if k != "arrays"}
        meta.update({"file": name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
                     "T": int(record["arrays"]["head_rollouts"].shape[-1])})
        provenance["samples"].append(meta)
        print(f"{name}: T={meta['T']} {meta['size_bytes'] / 1024:.0f} KiB")
    write_json(FIXTURE_DIR / "provenance.json", provenance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
