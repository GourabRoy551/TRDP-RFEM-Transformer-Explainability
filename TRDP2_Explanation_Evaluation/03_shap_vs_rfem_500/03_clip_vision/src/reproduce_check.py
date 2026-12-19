"""Reproducibility check: regenerate all 500 CLIP Vision records and recompute all metrics into ../tmp, then compare.

Records must be identical apart from runtimes/timestamps; metric CSVs must be byte-identical; the independent audit
must pass on the rerun. Writes outputs/metrics/reproducibility.json and removes the scratch folders.
"""

from __future__ import annotations

import filecmp
import json
import shutil
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP / "src"))

from generate import VOLATILE_KEYS, image_rows  # noqa: E402
from p01_paths import read_json, utc_now, write_json  # noqa: E402

PY = sys.executable
SCRATCH = ROOT / "tmp" / "vision_repro"
METRIC_FILES = ["per_image_metrics.csv", "summary_by_k.csv", "curve_points.csv", "summary_table.csv"]


def strip(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in VOLATILE_KEYS}


def main() -> int:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    out = {"created_utc": utc_now()}
    gen = subprocess.run([PY, str(EXP / "src" / "generate.py"), "--out", "../tmp/vision_repro/full",
                          "--log-name", "reproducibility_rerun"], cwd=EXP, capture_output=True, text=True)
    out["regeneration_exit_code"] = gen.returncode
    differing = [row["image_id"] for row in image_rows()
                 if strip(read_json(EXP / "outputs" / "values" / "full" / "records" / f"{row['image_id']}.json"))
                 != strip(read_json(SCRATCH / "full" / "records" / f"{row['image_id']}.json"))]
    out["records_compared"] = 500
    out["records_differing_excluding_runtime"] = differing
    patch_same = filecmp.cmp(EXP / "outputs" / "values" / "full" / "patch_level.csv",
                             SCRATCH / "full" / "patch_level.csv", shallow=False)
    out["patch_level_csv_byte_identical"] = patch_same
    met = subprocess.run([PY, str(EXP / "src" / "evaluate_metrics.py"), "--out", "../tmp/vision_repro/metrics_rerun"],
                         cwd=EXP, capture_output=True, text=True)
    out["metric_rerun_exit_code"] = met.returncode
    out["metric_files_byte_identical"] = {name: filecmp.cmp(EXP / "outputs" / "metrics" / name,
                                                            SCRATCH / "metrics_rerun" / name, shallow=False)
                                          for name in METRIC_FILES}
    out["metric_rerun_gate_passed"] = read_json(SCRATCH / "metrics_rerun" / "metric_checks.json")["gate_passed"]
    aud = subprocess.run([PY, str(EXP / "src" / "audit_recompute.py"), str(SCRATCH / "metrics_rerun")],
                         cwd=EXP, capture_output=True, text=True)
    out["audit_on_rerun_exit_code"] = aud.returncode
    out["all_checks_passed"] = (gen.returncode == 0 and not differing and patch_same and met.returncode == 0
                                and all(out["metric_files_byte_identical"].values())
                                and out["metric_rerun_gate_passed"] and aud.returncode == 0)
    write_json(EXP / "outputs" / "metrics" / "reproducibility.json", out)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(json.dumps(out, indent=1))
    return 0 if out["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
