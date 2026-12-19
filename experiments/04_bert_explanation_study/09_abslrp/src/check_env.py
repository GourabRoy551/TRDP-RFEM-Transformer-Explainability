"""Step 0 read-only preflight; run with rfem python -B. No model inference."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'abslrp_bert'
import os
# Preserve the existing model cache before redirecting writable application caches.
original_hf_home = os.environ.get('HF_HOME', str(Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'huggingface'))
os.environ['HF_HUB_CACHE'] = os.environ.get('HF_HUB_CACHE', os.environ.get('HUGGINGFACE_HUB_CACHE', str(Path(original_hf_home) / 'hub')))
for key, relative in [('TMP', 'tmp'), ('TEMP', 'tmp'), ('MPLCONFIGDIR', 'tmp/matplotlib'),
                      ('TORCH_HOME', 'cache/torch'), ('XDG_CACHE_HOME', 'cache')]:
    target = EXP / relative
    target.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(target)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
sys.path.insert(0, str(ROOT / 'bert_rfem_agnews' / '03_bert_embedding'))
from s1_common import *
ENV = gpu_guard.assert_rfem_env(require_cuda=False)
from importlib.metadata import version, PackageNotFoundError
from huggingface_hub import constants as hf_constants
sys.path.insert(0, str(EXP / 'tools'))
import abslrp_guard

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

packages = {}
for name in ['numpy', 'pandas', 'scipy', 'matplotlib', 'pyarrow', 'scikit-learn',
             'nvidia-ml-py', 'tqdm', 'shap', 'timm', 'einops', 'pydantic', 'torchvision', 'pypdf']:
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None

datasets, models, examples = {}, {}, {}
for ds, cfg in DATASETS.items():
    frame = load_texts(ds)
    datasets[ds] = {'n': len(frame), 'labels': frame.label.value_counts().sort_index().to_dict()}
    ns = dict(globals())
    exec(compile(cfg['shared'].read_text(encoding='utf-8'), str(cfg['shared']), 'exec'), ns)
    assert ns['MODEL_NAME'] == cfg['model'] and ns['MODEL_REVISION'] == cfg['revision']
    assert digest(cfg['source']) == ns['EXPECTED_SOURCE_SHA256']
    assert (ns['SEED'], ns['TIE_DRAWS'], ns['RANDOM_CONTROL_DRAWS'],
            ns['BOOTSTRAP_DRAWS'], ns['PROB_TOLERANCE']) == (42, 5, 5, 2000, 1e-4)
    snapshot = Path(hf_constants.HF_HUB_CACHE) / ('models--' + cfg['model'].replace('/', '--')) / 'snapshots' / cfg['revision']
    files = sorted(p.name for p in snapshot.iterdir()) if snapshot.is_dir() else []
    assert 'config.json' in files and 'vocab.txt' in files, (ds, snapshot)
    assert any(n in files for n in ['model.safetensors', 'pytorch_model.bin']), (ds, files)
    models[ds] = {'model': cfg['model'], 'revision': cfg['revision'],
                  'snapshot': str(snapshot), 'files': files, 'loaded': False}
    if ds == 'sst2':
        ns['source_tree'] = ast.parse(cfg['source'].read_text(encoding='utf-8-sig'))
        examples['S9'] = next({'text': t, 'source_label': label} for sid, t, label in ns['source_assignment']('sentences') if sid == 'S9')
    table = pd.read_csv(ROOT / 'bert_rfem_agnews' / '04_kernel_shap' / f'ALL_main_table_{ds}.csv')
    datasets[ds]['saved_main_table'] = table.to_dict(orient='records')

demos = load_demos('agnews')
examples['D1'] = demos.iloc[0].to_dict()
tool_hashes = {str(p.relative_to(EXP)): digest(p) for p in [EXP / 'START_WATCHDOG.bat', EXP / 'tools/abslrp_guard.py', EXP / 'tools/abslrp_watchdog.py']}
watchdog = {'fresh': abslrp_guard.outer_watchdog_alive(),
            'latest_line': abslrp_guard.WATCHDOG_LOG.read_text().splitlines()[-1],
            'age_s': time.time() - abslrp_guard.WATCHDOG_LOG.stat().st_mtime,
            'flags': {str(p): p.exists() for p in [abslrp_guard.FLAG, abslrp_guard.OLD_FLAG]},
            'locks': {str(p): p.exists() for p in [abslrp_guard.LOCK, abslrp_guard.OLD_LOCK]}}
result = {'utc': datetime.now(timezone.utc).isoformat(), 'env': ENV, 'packages': packages,
          'datasets': datasets, 'models': models, 'examples': examples, 'watchdog': watchdog,
          'tool_hashes': tool_hashes, 'gpu_computation': False, 'models_loaded': False,
          'note': 'CUDA device metadata only through assert_rfem_env; no tensors or inference on GPU.'}
output = EXP / 'outputs/checks/step0_environment.json'
output.write_text(json.dumps(result, indent=2, default=str), encoding='utf-8')
print(json.dumps(result, indent=2, default=str))
