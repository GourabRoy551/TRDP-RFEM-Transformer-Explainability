"""Prompt 01: verify the RFEM interpreter, packages, CUDA and offline model loading; write ENVIRONMENT.json.

Nothing is downloaded: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set and every load uses local_files_only=True.

Run:
    & '__RFEM_PYTHON__' shared\\src\\environment_check.py
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import csv  # noqa: E402
import importlib.metadata as md  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p01_paths import (  # noqa: E402
    EVALUATION_CSV, IMAGES_BASE, IMAGES_CSV, MODELS, RFEM_PYTHON, ROOT, utc_now, write_json,
)

S1 = "The film is a beautiful and moving portrait of human resilience."
PACKAGES = ["torch", "torchvision", "transformers", "tokenizers", "huggingface_hub", "safetensors", "numpy",
            "scipy", "pillow", "matplotlib", "pandas", "scikit-learn", "scikit-image", "shap", "pytest"]


def package_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def nvidia_smi() -> dict:
    try:
        line = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip().splitlines()[0]
        name, driver, memory = [x.strip() for x in line.split(",")]
        return {"name": name, "driver_version": driver, "memory_total": memory}
    except Exception as exc:  # pragma: no cover - informational
        return {"error": repr(exc)}


def guarded(fn):
    def wrapper(*args, **kwargs):
        try:
            return {"ok": True, **fn(*args, **kwargs)}
        except Exception as exc:
            return {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()}
    return wrapper


def resolved_files(repo: str) -> dict:
    from transformers.utils import cached_file

    out = {}
    for name in ("pytorch_model.bin", "model.safetensors", "config.json"):
        path = cached_file(repo, name, local_files_only=True, _raise_exceptions_for_missing_entries=False)
        out[name] = str(path) if path else None
    return out


@guarded
def check_bert() -> dict:
    import torch
    from transformers import BertForSequenceClassification, BertTokenizer

    repo = MODELS["bert"]["name_or_path"]
    tokenizer = BertTokenizer.from_pretrained(repo, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(repo, local_files_only=True, output_attentions=True).eval()
    inputs = tokenizer(S1, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    probs = torch.softmax(out.logits, dim=-1)[0]
    return {
        "repo": repo,
        "tokenizer_class": type(tokenizer).__module__ + "." + type(tokenizer).__name__,
        "tokenizer_mro": [c.__name__ for c in type(tokenizer).__mro__[:3]],
        "model_class": type(model).__name__,
        "attn_implementation": model.config._attn_implementation,
        "num_hidden_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "id2label": {str(k): v for k, v in model.config.id2label.items()},
        "attentions_returned": out.attentions is not None,
        "attentions_count": len(out.attentions),
        "attention_shape": list(out.attentions[0].shape),
        "s1_tokens": tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]),
        "s1_logits": [float(x) for x in out.logits[0]],
        "s1_prob_pos": float(probs[1]),
        "s1_prediction_index": int(probs.argmax()),
        "attention_row_sum_max_abs_err": float((out.attentions[0].sum(-1) - 1).abs().max()),
        "resolved_files": resolved_files(repo),
        "local_files_only": True,
    }


@guarded
def check_clip_text() -> dict:
    import torch
    from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer, CLIPTokenizerFast

    repo = MODELS["clip"]["name_or_path"]
    tokenizer = CLIPTokenizer.from_pretrained(repo, local_files_only=True)
    fast = CLIPTokenizerFast.from_pretrained(repo, local_files_only=True)
    model = CLIPTextModel.from_pretrained(repo, local_files_only=True, output_attentions=True).eval()
    enc = tokenizer(S1, padding="max_length", max_length=77, return_tensors="pt")
    ids = enc["input_ids"][0]
    eos_pos = int(ids.argmax())
    with torch.no_grad():
        out = model(**enc)
    att = out.attentions
    upper_max = max(float(a[0].triu(1).abs().max()) for a in att)

    # TRDP1 EOS rule (argmax of input ids) versus the frozen token counts for all 500 sentences.
    with EVALUATION_CSV.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    mismatched, slow_fast_diff = [], []
    for row in rows:
        e = tokenizer(row["text"], padding="max_length", max_length=77)
        f = fast(row["text"], padding="max_length", max_length=77)
        if e["input_ids"] != f["input_ids"]:
            slow_fast_diff.append(row["sentence_id"])
        n_real = int(sum(e["attention_mask"]))
        first_eos = e["input_ids"].index(tokenizer.eos_token_id)
        argmax_pos = max(range(77), key=lambda i: (e["input_ids"][i], -i))
        if not (argmax_pos == first_eos == n_real - 1 and n_real == int(row["clip_bpe_token_count"])):
            mismatched.append(row["sentence_id"])

    full = CLIPModel.from_pretrained(repo, local_files_only=True).eval()  # SHAP text backend class
    return {
        "repo": repo,
        "tokenizer_class": type(tokenizer).__module__ + "." + type(tokenizer).__name__,
        "tokenizer_fast_class": type(fast).__module__ + "." + type(fast).__name__,
        "clip_tokenizer_is_fast_alias": type(tokenizer) is type(fast),
        "model_class": type(model).__name__,
        "attn_implementation": model.config._attn_implementation,
        "num_hidden_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "max_position_embeddings": model.config.max_position_embeddings,
        "bos_token": tokenizer.bos_token, "bos_token_id": tokenizer.bos_token_id,
        "eos_token": tokenizer.eos_token, "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token, "pad_token_id": tokenizer.pad_token_id,
        "vocab_max_id_is_eos": int(tokenizer.eos_token_id) == max(tokenizer.get_vocab().values()),
        "attentions_returned": att is not None,
        "attentions_count": len(att),
        "attention_shape_padded": list(att[0].shape),
        "s1_eos_pos_argmax": eos_pos,
        "s1_trimmed_length": eos_pos + 1,
        "causal_upper_triangle_max_abs": upper_max,
        "eval500_eos_rule_consistent_count": len(rows) - len(mismatched),
        "eval500_eos_rule_mismatches": mismatched,
        "eval500_slow_fast_token_id_differences": slow_fast_diff,
        "shap_backend_clipmodel_loads": type(full).__name__,
        "resolved_files": resolved_files(repo),
        "local_files_only": True,
    }


@guarded
def check_clip_vision() -> dict:
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModel, CLIPVisionModelWithProjection

    repo = MODELS["clip"]["name_or_path"]
    processor = CLIPImageProcessor.from_pretrained(repo, local_files_only=True)
    model = CLIPVisionModel.from_pretrained(repo, local_files_only=True, output_attentions=True).eval()
    with IMAGES_CSV.open(encoding="utf-8", newline="") as stream:
        first = next(csv.DictReader(stream))
    pil = Image.open(IMAGES_BASE / first["image_path"]).convert("RGB")
    pixel_values = processor(images=pil, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        att_cpu = model(pixel_values=pixel_values).attentions
    gpu = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        model_gpu = CLIPVisionModel.from_pretrained(repo, local_files_only=True, output_attentions=True).eval().cuda()
        gpu["default_allow_tf32"] = {"cuda_matmul": torch.backends.cuda.matmul.allow_tf32,
                                     "cudnn": torch.backends.cudnn.allow_tf32}
        defaults = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        for label, tf32 in (("tf32_default", None), ("tf32_disabled", False)):
            if tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = tf32
                torch.backends.cudnn.allow_tf32 = tf32
            with torch.no_grad():
                att_gpu = model_gpu(pixel_values=pixel_values.cuda()).attentions
            gpu[f"attention_cpu_gpu_max_abs_diff_{label}"] = max(
                float((a.cpu() - b).abs().max()) for a, b in zip(att_gpu, att_cpu))
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = defaults
        with torch.no_grad():
            att_cpu_again = model(pixel_values=pixel_values).attentions
        gpu["cpu_rerun_max_abs_diff"] = max(float((a - b).abs().max()) for a, b in zip(att_cpu_again, att_cpu))
        gpu["device"] = torch.cuda.get_device_name(0)
        del model_gpu
        torch.cuda.empty_cache()
    proj = CLIPVisionModelWithProjection.from_pretrained(repo, local_files_only=True).eval()  # SHAP vision class
    return {
        "repo": repo,
        "processor_class": type(processor).__name__,
        "processor": {
            "do_resize": processor.do_resize, "size": dict(processor.size) if processor.size else None,
            "resample": int(processor.resample), "do_center_crop": processor.do_center_crop,
            "crop_size": dict(processor.crop_size) if processor.crop_size else None,
            "do_rescale": processor.do_rescale, "rescale_factor": processor.rescale_factor,
            "do_normalize": processor.do_normalize,
            "image_mean": list(processor.image_mean), "image_std": list(processor.image_std),
            "do_convert_rgb": processor.do_convert_rgb,
        },
        "model_class": type(model).__name__,
        "attn_implementation": model.config._attn_implementation,
        "num_hidden_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "image_size": model.config.image_size, "patch_size": model.config.patch_size,
        "first_image_id": first["image_id"],
        "pixel_values_shape": list(pixel_values.shape),
        "attentions_returned": att_cpu is not None,
        "attentions_count": len(att_cpu),
        "attention_shape": list(att_cpu[0].shape),
        "gpu_forward": gpu,
        "shap_backend_projection_model_loads": type(proj).__name__,
        "local_files_only": True,
    }


def main() -> int:
    import numpy as np
    import torch
    import transformers

    transformers.logging.set_verbosity_error()
    torch.manual_seed(0)
    np.random.seed(0)

    executable = Path(sys.executable)
    cuda = {
        "available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cuda.update({"gpu_name": torch.cuda.get_device_name(0), "compute_capability": f"{props.major}.{props.minor}",
                     "total_memory_gb": round(props.total_memory / 1024 ** 3, 2)})
    checks = {"bert": check_bert(), "clip_text": check_clip_text(), "clip_vision": check_clip_vision()}

    env = {
        "created_utc": utc_now(),
        "interpreter": {
            "sys_executable": str(executable),
            "required": str(RFEM_PYTHON),
            "matches_required": str(executable).lower() == str(RFEM_PYTHON).lower(),
            "python_version": platform.python_version(),
            "python_build": sys.version,
        },
        "platform": {"system": platform.system(), "release": platform.release(), "version": platform.version(),
                     "machine": platform.machine()},
        "packages": package_versions(),
        "cuda": cuda,
        "nvidia_smi": nvidia_smi(),
        "offline": {"HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"],
                    "TRANSFORMERS_OFFLINE": os.environ["TRANSFORMERS_OFFLINE"],
                    "local_files_only_everywhere": True, "downloads_attempted": False},
        "model_checks": checks,
        "notes": [
            "transformers 5.x: requesting output_attentions=True selects the eager attention implementation "
            "automatically; RFEM code must assert attn_implementation == 'eager' and attentions is not None.",
            "transformers 5.x: BertTokenizer and CLIPTokenizer are tokenizers-backed classes (the slow/fast split of "
            "4.x no longer exists), so TRDP1 (CLIPTokenizer) and the SHAP CLIP backend (CLIPTokenizerFast) "
            "resolve to the same implementation.",
            "TRDP1 scripts were written for a Python 3.12 venv with unspecified package versions (context.md §13); "
            "this environment differs, so TRDP1 parity must be re-established numerically in Prompt 02.",
            "torch default has cudnn.allow_tf32=True: the CLIP vision patch-embedding convolution then runs in TF32 "
            "and GPU attentions differ from CPU by ~1e-3, enough to flip K-sigma threshold decisions. RFEM GPU runs "
            "must set torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False; CPU float32 "
            "is the reference device for TRDP1 parity (TRDP1 never moves models to GPU).",
        ],
        "all_model_checks_ok": all(c.get("ok") for c in checks.values()),
    }
    write_json(ROOT / "ENVIRONMENT.json", env)
    print(f"python {env['interpreter']['python_version']} at {executable} (matches: "
          f"{env['interpreter']['matches_required']})")
    print(f"torch {env['packages']['torch']} transformers {env['packages']['transformers']} "
          f"cuda={cuda['available']} {cuda.get('gpu_name')}")
    for key, value in checks.items():
        print(f"{key}: ok={value['ok']}" + ("" if value["ok"] else f" error={value['error']}"))
    return 0 if env["all_model_checks_ok"] and env["interpreter"]["matches_required"] else 1


if __name__ == "__main__":
    sys.exit(main())
