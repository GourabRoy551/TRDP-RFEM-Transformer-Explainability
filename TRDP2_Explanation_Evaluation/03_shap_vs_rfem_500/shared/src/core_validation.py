"""Stage-by-stage comparison of the shared RFEM core with the TRDP1 golden fixtures.

Used by shared/tests/test_trdp1_regression.py and to write shared/reports/core_validation_metrics.json:
    & '__RFEM_PYTHON__' shared\\src\\core_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rfem_core as core  # noqa: E402
from p01_paths import ROOT, read_json, utc_now, write_json  # noqa: E402

FIXTURE_DIR = ROOT / "shared" / "tests" / "fixtures"
K_VALUES = [0.0, 0.3, 0.5, 1.0]
# float32 tolerances: the core is expected to be bit-identical on CPU; these bound any deviation.
ATOL = 1e-7
RTOL = 1e-6


def load_fixtures() -> list[tuple[dict, dict]]:
    provenance = read_json(FIXTURE_DIR / "provenance.json")
    out = []
    for meta in provenance["samples"]:
        with np.load(FIXTURE_DIR / meta["file"]) as data:
            out.append((meta, {k: data[k] for k in data.files}))
    return out


def run_core_on_fixture(meta: dict, arrays: dict, device: str = "cpu") -> core.RFEMResult:
    adapter = meta["adapter"]
    attentions = tuple(torch.from_numpy(a).unsqueeze(0).to(device) for a in arrays["raw_attentions"])
    if adapter == "clip_text":
        # TRDP1 trims the padded (1, 8, 77, 77) output with att[:, :, :T, :T]; rebuild that strided view so the
        # head-mean reduction in the standard rollout sees the same memory layout (sum order) as TRDP1.
        T = attentions[0].shape[-1]
        padded = []
        for a in attentions:
            full = torch.zeros(1, a.shape[1], 77, 77, dtype=a.dtype, device=device)
            full[:, :, :T, :T] = a
            padded.append(full[:, :, :T, :T])
        attentions = tuple(padded)
    return core.compute_rfem(attentions, adapter=adapter, filter_behavior=core.ADAPTERS[adapter]["filter_behavior"],
                             k_values=K_VALUES, eos_pos=meta.get("eos_pos"), keep_layer_norms=True,
                             with_standard_rollout=True)


def _diff(new, ref) -> dict:
    new = new.detach().cpu().numpy() if isinstance(new, torch.Tensor) else np.asarray(new)
    ref = np.asarray(ref)
    if new.shape != ref.shape:
        return {"shape_match": False, "new_shape": list(new.shape), "ref_shape": list(ref.shape),
                "max_abs_diff": float("inf"), "exact": False, "within_tolerance": False}
    diff = np.abs(new.astype(np.float64) - ref.astype(np.float64))
    return {"shape_match": True, "max_abs_diff": float(diff.max()) if diff.size else 0.0,
            "exact": bool(np.array_equal(new, ref)),
            "within_tolerance": bool(np.allclose(new, ref, atol=ATOL, rtol=RTOL))}


def compare_fixture(meta: dict, arrays: dict, device: str = "cpu") -> dict:
    result = run_core_on_fixture(meta, arrays, device)
    stages = {
        "layer_norms": _diff(result.layer_norms, arrays["layer_norms"]),
        "head_rollouts": _diff(result.head_rollouts, arrays["head_rollouts"]),
        "standard_rollout": _diff(result.standard_rollout, arrays["standard_rollout"]),
        "weights": _diff(result.weights, arrays["weights"]),
    }
    for i, k in enumerate(K_VALUES):
        kr = result.per_k[k]
        stages[f"K{k}_means"] = _diff(kr.means, arrays[f"k{i}_means"])
        stages[f"K{k}_stds"] = _diff(kr.stds, arrays[f"k{i}_stds"])
        stages[f"K{k}_thresholds"] = _diff(kr.thresholds, arrays[f"k{i}_thresholds"])
        stages[f"K{k}_filtered"] = _diff(kr.filtered, arrays[f"k{i}_filtered"])
        stages[f"K{k}_survival_pattern"] = _diff(kr.filtered != 0, arrays[f"k{i}_filtered"] != 0)
        stages[f"K{k}_aggregated"] = _diff(kr.aggregated, arrays[f"k{i}_aggregated"])
        if meta["adapter"] == "clip_vision":
            stages[f"K{k}_readout"] = _diff(kr.readout, arrays[f"k{i}_readout_row"][1:])
            stages[f"K{k}_patch_grid"] = _diff(core.patches_to_grid(kr.readout), arrays[f"k{i}_patch_grid"])
        else:
            stages[f"K{k}_readout"] = _diff(kr.readout, arrays[f"k{i}_readout_row"])
            display = core.trdp1_display_indices(meta["tokens"], adapter=meta["adapter"])
            stages[f"K{k}_display_values"] = _diff(kr.readout[display], arrays[f"k{i}_display_values"])
    return {"adapter": meta["adapter"], "sample_id": meta["sample_id"], "T": meta["T"], "device": device,
            "stages": stages,
            "all_within_tolerance": all(s["within_tolerance"] for s in stages.values()),
            "all_exact": all(s["exact"] for s in stages.values()),
            "max_abs_diff": max(s["max_abs_diff"] for s in stages.values())}


def main() -> int:
    reports = [compare_fixture(meta, arrays) for meta, arrays in load_fixtures()]
    write_json(ROOT / "shared" / "reports" / "core_validation_metrics.json",
               {"created_utc": utc_now(), "atol": ATOL, "rtol": RTOL, "k_values": K_VALUES, "fixtures": reports})
    for r in reports:
        print(f"{r['adapter']:12s} {r['sample_id']:3s} T={r['T']:2d} stages={len(r['stages'])} "
              f"exact={r['all_exact']} within_tol={r['all_within_tolerance']} max_abs_diff={r['max_abs_diff']:.3g}")
    return 0 if all(r["all_within_tolerance"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
