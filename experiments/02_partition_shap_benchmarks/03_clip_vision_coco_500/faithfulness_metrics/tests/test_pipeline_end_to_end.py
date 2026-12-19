"""End-to-end run of run_vision_metrics.main on a miniature SHAP run (temporary folders only).

A 3-image SHAP run is produced by the ported clip_vision_shap_500 ``run_shap.main`` with a
deterministic fake similarity in place of CLIP (real CLIPImageProcessor, offline). The metrics
runner is then pointed at that run (module paths redirected, same fake model) and must pass
every gate, write the five-row table, the per-image CSV, curve points and paginated figures,
and its numbers must recompute from its own outputs. No dataset image and no real CLIP forward
pass are used; nothing outside pytest's temporary directory is written.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from source_link import load_own_config

FIVE_ROWS = ["Deletion AUC ↓", "Insertion AUC ↑", "AOPC ↑", "Pointing/Localization Accuracy, 15 px ↑", "Pointing Accuracy, strict 0 px ↑"]


class FakeScorer:
    def __init__(self, *args) -> None:
        self.reference = None
        self.evaluated_images = 0
        self.forward_batches = 0

    def set_reference(self, image):
        self.reference = np.asarray(image, dtype=np.float64)

    def __call__(self, images):
        batch = np.asarray(images, dtype=np.float64)
        batch = batch[None] if batch.ndim == 3 else batch
        self.evaluated_images += int(batch.shape[0])
        self.forward_batches += 1
        return (1.0 - np.abs(batch - self.reference).mean(axis=(1, 2, 3))).reshape(-1, 1)


class FakeModel:
    training = False

    def parameters(self):
        import torch

        return [torch.ones(4), torch.arange(3, dtype=torch.float32)]


@pytest.fixture(scope="module")
def processor():
    try:
        from transformers import CLIPImageProcessor

        return CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"CLIP image processor not cached: {error}")


@pytest.fixture(scope="module")
def mini_run(tmp_path_factory, processor):
    import run_shap
    from PIL import Image

    project = tmp_path_factory.mktemp("shap_project").resolve()
    (project / "data" / "images").mkdir(parents=True)
    rng = np.random.default_rng(11)
    rows = []
    for index, (width, height) in enumerate([(320, 240), (240, 320), (300, 300)], start=1):
        pixels = (rng.random((height, width, 3)) * 255).astype(np.uint8)
        pixels[height // 3: 2 * height // 3, width // 3: 2 * width // 3] = [30, 200, 60]
        path = project / "data" / "images" / f"mini_{index}.jpg"
        Image.fromarray(pixels).save(path, quality=95)
        rows.append({"image_id": f"MINI_{index}", "image_path": f"data/images/{path.name}", "width": width, "height": height,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with (project / "data" / "images.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = json.loads((Path(run_shap.PROJECT_DIR) / "config.json").read_text(encoding="utf-8"))
    config.update({"input_path": str(project / "data" / "images.csv"), "output_root": str(project / "outputs"), "run_name": "mini",
                   "max_evals": 64, "stability_image_ids": ["MINI_1"], "stability_max_evals": 96, "expected_image_count": 3,
                   "expected_images_csv_sha256": None, "per_image_figures": "none", "device": "cpu"})
    (project / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert run_shap.main(["--config", str(project / "config.json"), "--no-figures"],
                         build_scorer=lambda args: (FakeScorer(), processor, "cpu", None)) == 0
    with (project / "outputs" / "values" / "mini" / "image_summary.csv").open(encoding="utf-8") as stream:
        crops = {r["image_id"]: [float(v) for v in r["crop_box_original"].split(";")] for r in csv.DictReader(stream)}
    boxes = tmp_path_factory.mktemp("annotations") / "boxes.csv"
    with boxes.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["image_id", "box_id", "target_object", "x0", "y0", "x1", "y1", "status", "note"])
        for image_id, (l, t, r, b) in crops.items():   # a box on the central block, inside the crop
            writer.writerow([image_id, 1, "green block", f"{l + (r - l) / 3:.2f}", f"{t + (b - t) / 3:.2f}",
                             f"{l + 2 * (r - l) / 3:.2f}", f"{t + 2 * (b - t) / 3:.2f}", "approved", "test"])
    return project, boxes


@pytest.fixture(scope="module")
def metrics_run(mini_run, processor, tmp_path_factory):
    import run_vision_metrics as rvm

    project, boxes = mini_run
    output = tmp_path_factory.mktemp("metrics_outputs")
    own = copy.deepcopy(load_own_config())
    own.update({"source_run_name": "mini", "expected_image_count": 3, "figure_page_size": 2})
    own["pointing_game"].update({"boxes_path": str(boxes), "boxes_sha256": hashlib.sha256(boxes.read_bytes()).hexdigest()})
    real_before = real_output_listing()
    patch = pytest.MonkeyPatch()
    for name, value in {"SOURCE_ROOT": project, "OUTPUT_DIR": output, "LOG_PATH": output / "run.log", "PLOTS_DIR": output / "plots",
                        "load_own_config": lambda: own, "load_model_and_processor": lambda *a, **k: (FakeModel(), processor),
                        "ClipImageSimilarity": FakeScorer}.items():
        patch.setattr(rvm, name, value)
    try:
        rvm.main()
    finally:
        patch.undo()
    assert real_output_listing() == real_before, "the redirected run wrote into the real metrics outputs folder"
    return project, boxes, output


def real_output_listing() -> dict[str, tuple[int, int]]:
    from source_link import OUTPUT_DIR

    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in OUTPUT_DIR.rglob("*") if p.is_file()}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_every_gate_passes(metrics_run):
    _, _, output = metrics_run
    checks = json.loads((output / "checks.json").read_text(encoding="utf-8"))
    assert checks["gate_passed"] is True, [k for k, v in checks["checks"].items() if not v]
    for name in ("source_run_gates_passed", "pointing_boxes_csv_matches_frozen_sha256", "pointing_boxes_no_image_excluded",
                 "model_in_eval_mode", "model_parameters_unchanged", "source_experiment_unchanged", "image_folder_unchanged",
                 "original_vs_stored_within_1e-05", "deletion_vs_stored_comprehensiveness_within_1e-05",
                 "insertion_vs_stored_sufficiency_within_1e-05", "pointing_boxes_still_frozen"):
        assert checks["checks"][name] is True, name
    assert checks["summary"]["images_faithfulness_crosschecked_all_fractions"] >= 1


def test_outputs_recompute_and_table_has_five_rows(metrics_run):
    from vision_metrics import curve_auc

    _, _, output = metrics_run
    per_image = read(output / "per_image_metrics.csv")
    points = read(output / "curve_points.csv")
    table = read(output / "summary_table.csv")
    assert [r["Metric"] for r in table] == FIVE_ROWS
    assert [r["image_id"] for r in per_image] == ["MINI_1", "MINI_2", "MINI_3"]
    for row in per_image:
        mine = [p for p in points if p["image_id"] == row["image_id"]]
        assert [int(p["step"]) for p in mine] == list(range(50))
        assert float(row["deletion_auc"]) == pytest.approx(curve_auc([float(p["deletion_score"]) for p in mine]), abs=1e-12)
        assert float(row["insertion_auc"]) == pytest.approx(curve_auc([float(p["insertion_score"]) for p in mine]), abs=1e-12)
    values = {r["Metric"]: float(r["CLIP Vision"]) for r in table}
    assert values["Deletion AUC ↓"] == pytest.approx(np.mean([float(r["deletion_auc"]) for r in per_image]), abs=1e-12)
    assert values["AOPC ↑"] == pytest.approx(np.mean([float(r["aopc"]) for r in per_image]), abs=1e-12)
    assert values[FIVE_ROWS[3]] == pytest.approx(np.mean([int(r["pointing_game_hit"]) for r in per_image]))
    assert values[FIVE_ROWS[4]] == pytest.approx(np.mean([int(r["pointing_game_hit_no_tolerance"]) for r in per_image]))


def test_figures_are_paginated(metrics_run):
    _, _, output = metrics_run
    for suffix in (".png", ".pdf"):
        assert (output / "plots" / f"deletion_insertion_curves_mean{suffix}").exists()
        for page in (1, 2):                      # 3 images, 2 per page
            assert (output / "plots" / "per_image_curves" / f"deletion_insertion_curves_page_{page:02d}{suffix}").exists()
            assert (output / "plots" / "pointing_game" / f"pointing_game_page_{page:02d}{suffix}").exists()
        assert not (output / "plots" / "per_image_curves" / f"deletion_insertion_curves_page_03{suffix}").exists()


def test_subset_run_scored_from_separate_folders(mini_run, processor, tmp_path):
    """Smoke-style use: a 2-image SHAP run in its own outputs root, scored into its own folder via the CLI options."""
    import run_shap
    import run_vision_metrics as rvm

    project, boxes = mini_run
    separate = tmp_path / "smoke_shap_outputs"
    assert run_shap.main(["--config", str(project / "config.json"), "--max-images", "2", "--run-name", "mini2",
                          "--output-root", str(separate)], build_scorer=lambda args: (FakeScorer(), processor, "cpu", None)) == 0
    own = copy.deepcopy(load_own_config())
    own["pointing_game"].update({"boxes_path": str(boxes), "boxes_sha256": hashlib.sha256(boxes.read_bytes()).hexdigest()})
    real_before = real_output_listing()
    patch = pytest.MonkeyPatch()
    for name, value in {"SOURCE_ROOT": project, "load_own_config": lambda: own,
                        "load_model_and_processor": lambda *a, **k: (FakeModel(), processor), "ClipImageSimilarity": FakeScorer}.items():
        patch.setattr(rvm, name, value)
    try:
        rvm.main(["--source-outputs-root", str(separate), "--source-run-name", "mini2", "--output-dir", str(tmp_path / "smoke_metrics"),
                  "--expected-image-count", "2"])
    finally:
        patch.undo()
    assert real_output_listing() == real_before
    checks = json.loads((tmp_path / "smoke_metrics" / "checks.json").read_text(encoding="utf-8"))
    assert checks["gate_passed"] is True and checks["checks"]["source_run_outputs_unchanged"] is True
    assert checks["checks"]["pointing_boxes_every_image_reviewed"] is True        # gate on the full frozen CSV
    assert [r["image_id"] for r in read(tmp_path / "smoke_metrics" / "per_image_metrics.csv")] == ["MINI_1", "MINI_2"]
    assert (tmp_path / "smoke_metrics" / "run.log").stat().st_size > 0
    assert len(read(tmp_path / "smoke_metrics" / "summary_table.csv")) == 5
    assert rvm.CURRENT_LOG == tmp_path / "smoke_metrics" / "run.log"
    with pytest.raises(RuntimeError, match="Pre-scoring gate failed"):           # wrong expected count is refused
        patch = pytest.MonkeyPatch()
        for name, value in {"SOURCE_ROOT": project, "load_own_config": lambda: own}.items():
            patch.setattr(rvm, name, value)
        try:
            rvm.main(["--source-outputs-root", str(separate), "--source-run-name", "mini2", "--output-dir", str(tmp_path / "bad"),
                      "--expected-image-count", "3"])
        finally:
            patch.undo()


def test_gate_blocks_metric_files_when_boxes_are_not_frozen(mini_run, processor, tmp_path):
    import run_vision_metrics as rvm

    project, boxes = mini_run
    own = copy.deepcopy(load_own_config())
    own.update({"source_run_name": "mini", "expected_image_count": 3})
    own["pointing_game"].update({"boxes_path": str(boxes), "boxes_sha256": "0" * 64})
    real_before = real_output_listing()
    patch = pytest.MonkeyPatch()
    for name, value in {"SOURCE_ROOT": project, "OUTPUT_DIR": tmp_path, "LOG_PATH": tmp_path / "run.log", "PLOTS_DIR": tmp_path / "plots",
                        "load_own_config": lambda: own}.items():
        patch.setattr(rvm, name, value)
    try:
        with pytest.raises(RuntimeError, match="Pre-scoring gate failed"):
            rvm.main()
    finally:
        patch.undo()
    assert not (tmp_path / "summary_table.csv").exists() and not (tmp_path / "per_image_metrics.csv").exists()
    assert real_output_listing() == real_before
