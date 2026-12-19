import sys
from pathlib import Path

import pytest

from p01_paths import EXPERIMENT_SUBDIRS, EXPERIMENTS, RFEM_PYTHON, SNAPSHOT_DIR, read_json


@pytest.mark.parametrize("key", sorted(EXPERIMENTS))
def test_experiment_structure(key):
    exp = EXPERIMENTS[key]
    missing = [sub for sub in EXPERIMENT_SUBDIRS if not (exp / sub).is_dir()]
    assert not missing, missing
    assert (exp / "README.md").is_file()
    config = read_json(exp / "config" / "experiment_config.json")
    assert config["adapter"] == key
    assert config["model"]["local_files_only"] is True
    assert config["numerics"]["gpu_allow_tf32"] is False


def test_root_documents_exist(root):
    for name in ["SPEC_LOCK.md", "SPEC_LOCK.json", "SOURCE_MANIFEST.json", "ENVIRONMENT.json"]:
        assert (root / name).is_file(), name
    assert SNAPSHOT_DIR.is_dir()


def test_running_under_rfem_interpreter():
    assert Path(sys.executable).resolve() == RFEM_PYTHON.resolve()


def test_environment_record(environment):
    assert environment["interpreter"]["matches_required"] is True
    assert environment["interpreter"]["python_version"].startswith("3.11")
    for package in ["torch", "transformers", "numpy", "scipy", "pillow", "matplotlib"]:
        assert environment["packages"][package], package
    assert "available" in environment["cuda"]
    assert environment["offline"]["local_files_only_everywhere"] is True
    assert environment["all_model_checks_ok"] is True


def test_model_checks(environment):
    checks = environment["model_checks"]
    bert, text, vision = checks["bert"], checks["clip_text"], checks["clip_vision"]
    assert bert["attn_implementation"] == text["attn_implementation"] == vision["attn_implementation"] == "eager"
    assert bert["attentions_count"] == text["attentions_count"] == vision["attentions_count"] == 12
    assert bert["num_attention_heads"] == 12 and vision["num_attention_heads"] == 12
    assert text["num_attention_heads"] == 8
    assert vision["attention_shape"] == [1, 12, 50, 50]
    assert vision["pixel_values_shape"] == [1, 3, 224, 224]
    assert text["causal_upper_triangle_max_abs"] == 0.0
    assert text["eval500_eos_rule_consistent_count"] == 500
    assert not text["eval500_slow_fast_token_id_differences"]
    assert bert["s1_prediction_index"] == 1  # S1 is POS
    for check in (bert, text):
        assert check["resolved_files"]["model.safetensors"] is None
        assert check["resolved_files"]["pytorch_model.bin"].endswith("pytorch_model.bin")
    if environment["cuda"]["available"]:
        assert vision["gpu_forward"]["attention_cpu_gpu_max_abs_diff_tf32_disabled"] < 1e-4
        assert vision["gpu_forward"]["cpu_rerun_max_abs_diff"] == 0.0
