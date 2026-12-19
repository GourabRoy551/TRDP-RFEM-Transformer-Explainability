"""Numerical equivalence with the reference and checkpoint / resume equivalence.

Both tests run the complete per-image pipeline (CLIP preprocessing, blur masker,
Partition SHAP, patch aggregation, faithfulness, stability) on three small synthetic
images. CLIP's forward pass is replaced by a deterministic fake similarity
(1 - mean |x - x_original|, so the original scores 1); the real CLIPImageProcessor is
used, loaded offline from the local cache. No dataset image is touched.

1. reference ``clip_vision_shap/src/run_shap.py`` vs this port: identical values;
2. uninterrupted run vs crashed-after-two-images + ``--resume``: identical values.
Only wall-clock fields (runtime_seconds, rerun_runtime_seconds) may differ.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True  # importing the reference module must not write into it

import numpy as np  # noqa: E402

try:  # rfem: shap must be imported before torch (pyarrow DLL issue)
    import shap  # noqa: F401
except ImportError:
    shap = None

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE_SRC = PROJECT.parents[1] / "clip_vision_shap" / "src"
sys.path.insert(0, str(PROJECT / "src"))

import run_shap  # noqa: E402

TIME_FIELDS = {"runtime_seconds", "rerun_runtime_seconds"}


class FakeScorer:
    """Stands in for ClipImageSimilarity; optionally crashes on the n-th image."""

    def __init__(self, crash_on_image: int | None = None) -> None:
        self.reference = None
        self.evaluated_images = 0
        self.forward_batches = 0
        self.images_started = 0
        self.crash_on_image = crash_on_image

    def set_reference(self, image: np.ndarray) -> None:
        self.images_started += 1
        if self.crash_on_image and self.images_started == self.crash_on_image:
            raise RuntimeError("simulated crash")
        self.reference = np.asarray(image, dtype=np.float64)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        batch = np.asarray(images, dtype=np.float64)
        batch = batch[None] if batch.ndim == 3 else batch
        self.evaluated_images += int(batch.shape[0])
        self.forward_batches += 1
        return (1.0 - np.abs(batch - self.reference).mean(axis=(1, 2, 3))).reshape(-1, 1)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: v for k, v in row.items() if k not in TIME_FIELDS} for row in csv.DictReader(stream)]


class PipelineEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shap is None:
            raise unittest.SkipTest("shap is not installed")
        try:
            from transformers import CLIPImageProcessor

            cls.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
        except Exception as error:  # noqa: BLE001
            raise unittest.SkipTest(f"CLIP image processor not cached: {error}")
        from PIL import Image

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "data" / "images").mkdir(parents=True)
        rng = np.random.default_rng(7)
        rows = []
        for index, (width, height) in enumerate([(320, 240), (240, 300), (256, 256)], start=1):
            pixels = (rng.random((height, width, 3)) * 255).astype(np.uint8)
            pixels[height // 4: height // 2, width // 3: 2 * width // 3] = [220, 40, 40]  # one salient block
            path = root / "data" / "images" / f"synthetic_{index}.png"
            Image.fromarray(pixels).save(path)
            rows.append({"image_id": f"SYN_{index}", "image_path": str(path), "width": width, "height": height,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        cls.images_csv = root / "data" / "images.csv"
        with cls.images_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        base = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
        base.update({"input_path": str(cls.images_csv), "output_root": str(root / "out"), "max_evals": 64,
                     "stability_image_ids": ["SYN_1"], "stability_max_evals": 96, "expected_image_count": None,
                     "expected_images_csv_sha256": None, "per_image_figures": "none", "figure_page_size": 2})
        cls.config = root / "config.json"
        cls.config.write_text(json.dumps(base), encoding="utf-8")
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def run_port(self, run_name: str, scorer: FakeScorer, *extra: str) -> int:
        return run_shap.main(["--config", str(self.config), "--run-name", run_name, *extra],
                             build_scorer=lambda args: (scorer, self.processor, "cpu", None))

    def assert_same_outputs(self, first: str, second: str) -> None:
        for name in ("image_summary.csv", "patch_shap_values.csv"):
            self.assertEqual(read_rows(self.out / "values" / first / name), read_rows(self.out / "values" / second / name), name)
        for name in ("faithfulness.csv", "stability.csv"):
            self.assertEqual(read_rows(self.out / "evaluation" / first / name),
                             read_rows(self.out / "evaluation" / second / name), name)
        with np.load(self.out / "values" / first / "shap_arrays.npz") as a, np.load(self.out / "values" / second / "shap_arrays.npz") as b:
            self.assertEqual(sorted(a.files), sorted(b.files))
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_port_reproduces_reference_numbers(self) -> None:
        """Reference run_shap.main and the port give identical values on the same inputs."""
        spec = importlib.util.spec_from_file_location("reference_run_shap", REFERENCE_SRC / "run_shap.py")
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        reference.load_model_and_processor = lambda name, device, local: (object(), self.processor)
        reference.ClipImageSimilarity = lambda model, processor, device: FakeScorer()
        argv = ["run_shap.py", "--config", str(self.config), "--input", str(self.images_csv), "--output-root", str(self.out),
                "--run-name", "reference", "--max-evals", "64", "--stability-image-ids", "SYN_1",
                "--stability-max-evals", "96", "--no-figures", "--device", "cpu"]
        with mock.patch.object(sys, "argv", argv):
            reference.main()
        self.assertEqual(self.run_port("port", FakeScorer(), "--no-figures", "--device", "cpu"), 0)
        self.assert_same_outputs("reference", "port")
        self.assertFalse(list(REFERENCE_SRC.glob("__pycache__")), "reference folder must stay untouched")

    def test_resume_after_crash_equals_uninterrupted_run(self) -> None:
        self.assertEqual(self.run_port("full", FakeScorer()), 0)
        with self.assertRaises(RuntimeError):
            self.run_port("crashed", FakeScorer(crash_on_image=3))
        checkpoints = sorted(p.name for p in (self.out / "values" / "crashed" / "per_image").iterdir())
        self.assertEqual(checkpoints, ["SYN_1.json", "SYN_1.npz", "SYN_2.json", "SYN_2.npz"])
        with self.assertRaises(FileExistsError):  # an existing run is never overwritten without --resume
            self.run_port("crashed", FakeScorer())
        self.assertEqual(self.run_port("crashed", FakeScorer(), "--resume"), 0)
        config = json.loads((self.out / "values" / "crashed" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["images_resumed_from_checkpoint"], 2)
        self.assert_same_outputs("full", "crashed")
        gates = json.loads((self.out / "evaluation" / "crashed" / "gates.json").read_text(encoding="utf-8"))
        self.assertTrue(gates["passed"], gates)
        pages = sorted(p.name for p in (self.out / "plots" / "full" / "overview").glob("*.png"))
        self.assertEqual(pages, ["all_images_patch_shap_overview_page_01.png", "all_images_patch_shap_overview_page_02.png"])

    def test_resume_refuses_changed_settings(self) -> None:
        self.assertEqual(self.run_port("settings", FakeScorer(), "--no-figures"), 0)
        with self.assertRaises(RuntimeError):
            self.run_port("settings", FakeScorer(), "--no-figures", "--resume", "--seed", "43")


if __name__ == "__main__":
    unittest.main()
