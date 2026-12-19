"""Run first:  __RFEM_PYTHON__ final_tools\\check_env.py"""
import importlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_guard

info = gpu_guard.assert_rfem_env()
for pkg in ['numpy', 'pandas', 'scipy', 'matplotlib', 'pyarrow', 'sklearn', 'pynvml', 'tqdm', 'shap']:
    try:
        m = importlib.import_module(pkg)
        info[pkg] = getattr(m, '__version__', 'ok')
    except Exception:
        info[pkg] = 'MISSING' + (' (optional: only for the cross-check)' if pkg == 'shap' else '')
print(json.dumps(info, indent=1))
