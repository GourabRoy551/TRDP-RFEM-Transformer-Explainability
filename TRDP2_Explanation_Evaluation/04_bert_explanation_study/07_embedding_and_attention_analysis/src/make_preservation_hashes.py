"""SHA-256 lists of both projects (read-only check for the final-report sessions).

Usage:  __RFEM_PYTHON__ 03_bert_embedding\\make_preservation_hashes.py before
        (Session 3 runs it again with 'after' and diffs the files.)

Format matches preservation/sst2_sha256_before.txt: '<sha256> *<path relative to the experiment folder>'.
Excluded from the AG News list: the new-work outputs of the final sessions (they are meant to change),
the lock/flag files, and __pycache__ folders (created by importing final_tools/gpu_guard.py).
"""
import sys
from pathlib import Path
AGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGN / 'final_tools'))
import gpu_guard
gpu_guard.assert_rfem_env()

import hashlib, json, time
from datetime import datetime, timezone

BASE = AGN.parent                                   # bert_rfem_meghna_content_mask_experiment
SST2 = BASE / 'bert_rfem_from_zero'
OUT = AGN / 'final_preservation'
NEW_WORK = {'03_bert_embedding', '04_kernel_shap', 'final_report', 'final_figures', 'final_logs',
            'final_preservation', 'final_numbers.json', 'GPU_BUSY.lock', 'THERMAL_STOP.flag'}


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def listing(root, exclude_top=()):
    files = []
    for p in root.rglob('*'):
        rel_parts = p.relative_to(root).parts
        if rel_parts[0] in exclude_top or '__pycache__' in rel_parts or not p.is_file():
            continue
        files.append(p)
    return sorted(files, key=lambda p: p.relative_to(BASE).as_posix())


def write_list(name, files, tag):
    t0 = time.time()
    lines = [f'{sha256(p)} *{p.relative_to(BASE).as_posix()}' for p in files]
    path = OUT / f'{tag}_{name}_sha256.txt'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    nbytes = sum(p.stat().st_size for p in files)
    print(f'{path.name}: {len(lines)} files, {nbytes / 1e9:.2f} GB, {time.time() - t0:.0f} s', flush=True)
    return {'file': path.name, 'n_files': len(lines), 'bytes': nbytes}


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'before'
    OUT.mkdir(exist_ok=True)
    meta = {'tag': tag, 'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'env': gpu_guard.env_info(), 'excluded_from_agnews': sorted(NEW_WORK) + ['**/__pycache__']}
    meta['sst2'] = write_list('sst2', listing(SST2), tag)
    meta['agnews'] = write_list('agnews', listing(AGN, NEW_WORK), tag)
    (OUT / f'{tag}_manifest.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print('done')
