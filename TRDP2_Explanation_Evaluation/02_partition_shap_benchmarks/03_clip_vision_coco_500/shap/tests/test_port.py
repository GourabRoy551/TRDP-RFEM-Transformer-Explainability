"""Port checks for the 500-image experiment (no CLIP forward pass, no real-image SHAP).

* the scientific modules are byte-identical to the reference experiment;
* the locked settings equal the reference configuration;
* the frozen Phase 2 image list loads with hash checks (500 images);
* the additions for 500 images behave: stability selection, figure policy,
  checkpoints, output-folder protection, paginated figures, run and model gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:  # rfem: shap must be imported before torch (pyarrow DLL issue)
    import shap  # noqa: F401
except ImportError:
    pass

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
REFERENCE = PROJECT.parents[1] / "clip_vision_shap"
sys.path.insert(0, str(SRC))

import make_plots  # noqa: E402
import run_shap  # noqa: E402

FROZEN_IMAGES_SHA256 = "114e2d9cf13b8ec3b418d357b2193779c5ed968443e6fc4f8fff8c874c916c19"
LOCKED_KEYS = ("model_name", "max_evals", "batch_size", "blur_kernel", "patch_size", "faithfulness_fractions",
               "faithfulness_random_repeats", "seed", "stability_max_evals", "local_files_only", "device", "input_path")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReferenceFidelityTest(unittest.TestCase):
    def setUp(self) -> None:
        if not (REFERENCE / "src").exists():
            self.skipTest(f"reference experiment not found at {REFERENCE}")

    def test_scientific_modules_are_byte_identical(self) -> None:
        for name in ("model_wrapper.py", "patch_aggregation.py", "evaluate_faithfulness.py"):
            self.assertEqual(sha256(SRC / name), sha256(REFERENCE / "src" / name), name)

    def test_locked_settings_equal_reference(self) -> None:
        mine = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
        ref = json.loads((REFERENCE / "config.json").read_text(encoding="utf-8"))
        for key in LOCKED_KEYS:
            self.assertEqual(mine[key], ref[key], key)

    def test_explain_image_matches_reference_call(self) -> None:
        """The SHAP call itself (masker, explainer, budget) is unchanged."""
        def body(path: Path) -> str:
            text = path.read_text(encoding="utf-8")
            start = text.index("def explain_image(")
            return text[start:text.index("\n\n\n", start)]
        self.assertEqual(body(SRC / "run_shap.py"), body(REFERENCE / "src" / "run_shap.py"))

    def test_shap_imported_before_torch(self) -> None:
        text = (SRC / "run_shap.py").read_text(encoding="utf-8")
        self.assertLess(text.index("    import shap"), text.index("from model_wrapper import"))
        self.assertLess(text.index("    import shap"), text.index("    import torch"))


class FrozenInputTest(unittest.TestCase):
    def test_images_csv_is_the_frozen_phase2_list(self) -> None:
        config = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
        path = PROJECT / config["input_path"]
        self.assertEqual(sha256(path), FROZEN_IMAGES_SHA256)
        self.assertEqual(config["expected_images_csv_sha256"], FROZEN_IMAGES_SHA256)
        images = run_shap.load_images(path, check_hashes=True)  # re-hashes all 500 files
        self.assertEqual(len(images), config["expected_image_count"])
        self.assertEqual(len({i["image_id"] for i in images}), 500)
        self.assertTrue(all(i["image_id"].startswith("COCO_") and i["path"].exists() for i in images))
        self.assertEqual(images[0]["image_id"], "COCO_000000177489")


class SelectionPolicyTest(unittest.TestCase):
    images = [{"image_id": f"COCO_{i:012d}"} for i in range(1, 11)]

    def test_stability_subset_is_first_n_or_explicit(self) -> None:
        self.assertEqual(run_shap.stability_ids(self.images, None, 3), ["COCO_000000000001", "COCO_000000000002", "COCO_000000000003"])
        self.assertEqual(run_shap.stability_ids(self.images, ["coco_000000000007"], 3), ["COCO_000000000007"])
        self.assertEqual(run_shap.stability_ids(self.images, None, 0), [])

    def test_figure_policy(self) -> None:
        self.assertEqual(len(run_shap.figure_ids(self.images, "all")), 10)
        self.assertEqual(run_shap.figure_ids(self.images, "none"), set())
        self.assertEqual(run_shap.figure_ids(self.images, "2"), {"COCO_000000000001", "COCO_000000000002"})


class CheckpointTest(unittest.TestCase):
    def test_record_round_trip_and_folder_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name, dirs = run_shap.make_output_dirs(root, "run", resume=False)
            with self.assertRaises(FileExistsError):
                run_shap.make_output_dirs(root, "run", resume=False)
            self.assertEqual(run_shap.make_output_dirs(root, "run", resume=True)[0], name)
            folder = dirs["values"] / "per_image"
            self.assertIsNone(run_shap.load_record(folder, "X"))
            record = {"summary": {"image_id": "X", "score": np.float64(1.0)}, "patch_rows": [], "faithfulness_rows": [],
                      "stability_row": None}
            grid = np.arange(49, dtype=float).reshape(7, 7)
            run_shap.save_record(folder, "X", record, {"patch_shap": grid, "base_value": np.array(0.5)})
            loaded, arrays = run_shap.load_record(folder, "X")
            self.assertEqual(loaded["summary"]["score"], 1.0)
            np.testing.assert_array_equal(arrays["patch_shap"], grid)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["X.json", "X.npz"])  # no temp files left


class FigureTest(unittest.TestCase):
    def test_global_plot_paginates_and_gallery_page(self) -> None:
        rng = np.random.default_rng(0)
        grids = {f"COCO_{i:012d}": rng.random((7, 7)) for i in range(60)}
        inputs = {k: rng.random((224, 224, 3)).astype(np.float32) for k in list(grids)[:3]}
        with tempfile.TemporaryDirectory() as tmp:
            stems = make_plots.save_global_patch_plot(grids, Path(tmp) / "global")
            self.assertEqual([s.name for s in stems], ["global_page_01", "global_page_02"])  # 50 + 10 bars
            for stem in stems:
                self.assertTrue(stem.with_suffix(".png").stat().st_size > 10_000)
                self.assertTrue(stem.with_suffix(".pdf").exists())
            ten = dict(list(grids.items())[:10])
            self.assertEqual(make_plots.save_global_patch_plot(ten, Path(tmp) / "ten"), [Path(tmp) / "ten"])  # reference layout
            make_plots.save_overview_gallery(inputs, {k: grids[k] for k in inputs}, Path(tmp) / "overview" / "page_01")
            self.assertTrue((Path(tmp) / "overview" / "page_01.png").exists())

    def test_config_figures_and_stability_follow_reference(self) -> None:
        config = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["per_image_figure_formats"], ["png", "pdf"])
        self.assertEqual(config["per_image_figure_dpi"], 200)
        first = run_shap.load_images(PROJECT / config["input_path"], check_hashes=False)[0]["image_id"]
        self.assertEqual(config["stability_image_ids"], [first])  # one image, like I1 in the reference

    def test_per_image_formats(self) -> None:
        saved = dict(make_plots.PER_IMAGE_SAVE)
        try:
            make_plots.configure_per_image(["png"], 60)
            summary = {"image_id": "T", "score": 1.0, "base_value": 0.5, "additivity_residual": 0.0}
            with tempfile.TemporaryDirectory() as tmp:
                make_plots.save_patch_bar(summary, np.linspace(-1, 1, 49).reshape(7, 7), Path(tmp) / "bar")
                self.assertTrue((Path(tmp) / "bar.png").exists())
                self.assertFalse((Path(tmp) / "bar.pdf").exists())
        finally:
            make_plots.PER_IMAGE_SAVE.update(saved)


class GateTest(unittest.TestCase):
    def summary(self, image_id: str, **overrides) -> dict:
        row = {"image_id": image_id, "score": 1.0, "additivity_residual": 0.0, "patch_conservation_error": 1e-16,
               "base_minus_fully_blurred": 0.0, "shap_model_evaluations": 500}
        row.update(overrides)
        return row

    def args(self) -> argparse.Namespace:
        return argparse.Namespace(max_evals=500, patch_size=32, no_stability=False, gate_tolerances={})

    def test_model_gates(self) -> None:
        images, grids = [{"image_id": "A"}], {"A": np.zeros((7, 7))}
        ok = {"eval_mode": True, "checksum_before": 1.5, "checksum_after": 1.5}
        good = run_shap.evaluate_gates(self.args(), images, [self.summary("A")], grids, [{"image_id": "A"}], ["A"], ok)
        self.assertTrue(good["passed"])
        changed = dict(ok, checksum_after=1.6)
        self.assertFalse(run_shap.evaluate_gates(self.args(), images, [self.summary("A")], grids, [{"image_id": "A"}], ["A"], changed)["passed"])
        training = dict(ok, eval_mode=False)
        self.assertFalse(run_shap.evaluate_gates(self.args(), images, [self.summary("A")], grids, [{"image_id": "A"}], ["A"], training)["passed"])

    def test_gates_pass_and_fail(self) -> None:
        images = [{"image_id": "A"}, {"image_id": "B"}]
        grids = {"A": np.zeros((7, 7)), "B": np.zeros((7, 7))}
        stab = [{"image_id": "A"}]
        good = run_shap.evaluate_gates(self.args(), images, [self.summary("A"), self.summary("B")], grids, stab, ["A"])
        self.assertTrue(good["passed"], good)
        bad = run_shap.evaluate_gates(self.args(), images, [self.summary("A"), self.summary("B", additivity_residual=1e-3)],
                                      grids, stab, ["A"])
        self.assertFalse(bad["passed"])
        missing = run_shap.evaluate_gates(self.args(), images, [self.summary("A")], {"A": grids["A"]}, [], ["A"])
        failed = {c["name"] for c in missing["checks"] if not c["passed"]}
        self.assertIn("every selected image explained", failed)
        self.assertIn("stability re-run done for every subset image", failed)
        report = make_plots.build_run_report(
            {"model_name": "m", "blur_kernel": 128, "max_evals": 500, "values_dir": "v", "plots_dir": "p", "evaluation_dir": "e"},
            [dict(self.summary("A"), original_width=640, original_height=480, crop_fraction_kept=0.75, base_value=0.4,
                  sum_shap_values=0.6, top_positive_patch="(0,0)", top_negative_patch="none")], [], [], good)
        self.assertIn("## Validation gates", report)


if __name__ == "__main__":
    unittest.main()
