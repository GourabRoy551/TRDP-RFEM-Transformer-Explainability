"""Prompt 09 final gate: rebuild reproducibility, independent audit, every test suite, figure inspection -> checks.json.

``all_checks_passed`` is true only when every build check, the audit, the rebuild comparison and every test suite pass
and every required deliverable exists.

Run (from rfem_500_experiments/):
    & '__RFEM_PYTHON__' comparison\\src\\finalize_checks.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COMP, ROOT, read_json, sha256_file, utc_now, write_json  # noqa: E402

PY = sys.executable
OUTPUTS = ["summary_tables.csv", "summary_tables.md", "summary_tables.tex", "paired_comparisons.csv",
           "data/per_sample_bert.csv", "data/per_sample_clip_text.csv", "data/per_sample_clip_vision.csv",
           "data/runtime_comparison.csv"]
SUITES = {"prompt01": "tests", "shared_core": "shared/tests", "bert": "bert_rfem_500/tests",
          "clip_text": "clip_text_rfem_500/tests", "clip_vision": "clip_vision_rfem_500/tests", "comparison": "comparison/tests"}
FIGURES_INSPECTED = {
    "inspected": True,
    "fixes_applied": ["CLIP Text overview AOPC axis now includes zero (bars were hanging from the top)",
                      "paired-improvement legend moved off the data; headroom above the zero line",
                      "sparsity figure: overlapping direct labels removed, distinct markers/line styles, legends moved",
                      "paired-text CLIP SHAP axis tick labels thinned (overlap)"],
    "checked_for": ["clipping", "unreadable labels", "overwritten pages", "incorrect legends", "misleading scales"],
}


def run_suite(path: str) -> dict:
    proc = subprocess.run([PY, "-m", "pytest", path, "-p", "no:cacheprovider", "-q", "--basetemp",
                           str(ROOT / "tmp" / f"pytest_final_{Path(path).parts[0]}")], cwd=ROOT, capture_output=True, text=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()
    summary = next((line for line in reversed(tail) if " passed" in line or " failed" in line or " error" in line), "")
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", summary)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", summary)) else 0
    errors = int(m.group(1)) if (m := re.search(r"(\d+) error", summary)) else 0
    return {"exit_code": proc.returncode, "passed": passed, "failed": failed, "errors": errors, "summary": summary}


def main() -> int:
    before = {name: sha256_file(COMP / name) for name in OUTPUTS}
    rebuild = subprocess.run([PY, str(COMP / "src" / "build_comparison.py")], cwd=ROOT, capture_output=True, text=True)
    after = {name: sha256_file(COMP / name) for name in OUTPUTS}
    audit = subprocess.run([PY, str(COMP / "src" / "audit_recompute.py")], cwd=ROOT, capture_output=True, text=True)
    suites = {name: run_suite(path) for name, path in SUITES.items()}
    build = read_json(COMP / "logs" / "build_checks.json")
    audit_json = read_json(COMP / "logs" / "audit_recompute.json")
    deliverables = ["summary_tables.csv", "summary_tables.md", "summary_tables.tex", "paired_comparisons.csv",
                    "FINAL_COMPARISON.md", "REPRODUCIBILITY.md", "FINAL_AUDIT.md"]
    present = {d: (COMP / d).exists() for d in deliverables}
    checks = {
        "build_verification_checks": build["all_checks_passed"],
        "rebuild_exit_code_zero": rebuild.returncode == 0,
        "rebuild_outputs_byte_identical": before == after,
        "independent_audit_passed": audit.returncode == 0 and audit_json["all_checks_passed"],
        **{f"tests_{name}": s["exit_code"] == 0 and s["failed"] == 0 and s["errors"] == 0 and s["passed"] > 0
           for name, s in suites.items()},
        "figures_inspected": FIGURES_INSPECTED["inspected"],
        "required_deliverables_present": all(present.values()),
    }
    result = {
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "build_checks": build["checks"],
        "audit": audit_json["checks"],
        "test_suites": suites,
        "test_totals": {"passed": sum(s["passed"] for s in suites.values()),
                        "failed": sum(s["failed"] for s in suites.values())},
        "rebuild_output_sha256": after,
        "figures": FIGURES_INSPECTED,
        "deliverables_present": present,
        "created_utc": utc_now(),
    }
    write_json(COMP / "checks.json", result)
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    for name, s in suites.items():
        print(f"  {name}: {s['summary']}")
    print("all_checks_passed =", result["all_checks_passed"])
    return 0 if result["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
