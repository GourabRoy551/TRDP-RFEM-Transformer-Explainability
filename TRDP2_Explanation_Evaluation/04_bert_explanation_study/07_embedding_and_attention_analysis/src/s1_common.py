"""Session 1 common block: imports, paths, data, frozen stopword list, token groups.

Every Session 1 script starts with
    from s1_common import *            # 1) all libraries, BEFORE any CUDA call (an early CUDA call breaks
                                       #    later imports on this laptop, WinError 6714; same order as the notebooks)
    ENV = gpu_guard.assert_rfem_env()  # 2) the guard: rfem interpreter + CUDA, before any work
This module does no work and never touches CUDA.
"""
# ---- import block (mirrors cell 1 of 01_our_rfem_agnews.ipynb, plus the libraries Session 1 needs) ----
import ast, contextlib, copy, hashlib, inspect, io, json, math, os, random, re, shutil, string, subprocess, sys, textwrap, threading, time, types, warnings
import importlib.metadata
os.environ.setdefault('HF_HUB_OFFLINE', '1')            # models are loaded from the local cache only
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet
import scipy.stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm.auto import tqdm
from transformers import BertTokenizer, BertForSequenceClassification
try:
    import pynvml
except ImportError:
    pynvml = None
try:
    from IPython.display import display, Markdown, Image
except ImportError:
    display = Markdown = Image = None
import torch
import torch.nn.functional as F

# ---- paths ----
S1_DIR = Path(__file__).resolve().parent                 # 03_bert_embedding
AGN = S1_DIR.parent                                      # bert_rfem_agnews
SST2_ROOT = AGN.parent / 'bert_rfem_from_zero'
FIG_OUT = AGN / 'final_figures'
NUMBERS_JSON = AGN / 'final_numbers.json'
sys.path.insert(0, str(AGN / 'final_tools'))
import gpu_guard

DATASETS = {
    'sst2': dict(label='SST-2', shared=SST2_ROOT / 'shared_code' / 'rfem_shared.py',
                 source=SST2_ROOT / '01_our_rfem' / 'source' / 'rfem_pipeline.py',
                 model='textattack/bert-base-uncased-SST-2', revision='95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2',
                 n_texts=872),
    'agnews': dict(label='AG News', shared=AGN / 'shared_code' / 'rfem_shared_agnews.py',
                   source=AGN / '01_our_rfem' / 'source' / 'rfem_pipeline.py',
                   model='textattack/bert-base-uncased-ag-news', revision='fe417ad660b1657142f66353a184dc0c7e6d2e48',
                   n_texts=1000),
}


def out_dir(ds):
    d = S1_DIR / 'outputs' / ds
    (d / 'logs').mkdir(parents=True, exist_ok=True)
    return d


def load_texts(ds):
    """The evaluated texts: SST-2 = all 872 validation sentences; AG News = the frozen 1,000-text main sample."""
    if ds == 'sst2':
        v = pd.read_parquet(SST2_ROOT / 'shared_data' / 'sst2' / 'data' / 'validation-00000-of-00001.parquet')
        assert list(v.columns) == ['idx', 'sentence', 'label'] and len(v) == 872
        f = pd.DataFrame(dict(sentence_id=[f'sst2_validation_{i:05d}' for i in v['idx']], text=v['sentence'],
                              label=v['label']))
    else:
        m = pd.read_csv(AGN / 'shared_data' / 'ag_news' / 'main_test1000_seed42.csv')
        assert len(m) == 1000
        f = m[['sentence_id', 'text', 'label']].copy()
    assert f.sentence_id.is_unique and len(f) == DATASETS[ds]['n_texts']
    return f.reset_index(drop=True)


def load_demos(ds):
    """D1-D10 (AG News) from the frozen CSV. (SST-2 S1-S10 are added in Step 3, where they are first needed.)"""
    assert ds == 'agnews'
    return pd.read_csv(AGN / 'shared_data' / 'ag_news' / 'demonstrations_D1_D10_seed42.csv')


# ---- saved per-token scores of the existing methods (the runs used by the report) ----
SAVED_RUNS = {
    'sst2': dict(ours=SST2_ROOT / '01_our_rfem' / 'outputs' / 'ours_20261019T113925_919912Z' / 'validation',
                 meghna=SST2_ROOT / '02_meghna_rfem' / 'outputs' / 'meghna_20261019T120943_277132Z' / 'validation',
                 note='runs named in bert_rfem_from_zero/comparison/outputs/comparison_20261019T130547_262107Z run_config'),
    'agnews': dict(ours=AGN / '01_our_rfem' / 'outputs' / 'ours_20261102T144811_141572Z' / 'main',
                   meghna=AGN / '02_meghna_rfem' / 'outputs' / 'meghna_20261102T160209_339660Z' / 'main',
                   note='the only complete main runs (as selected by report_figures/make_agnews_appendix.py)'),
}
SAVED_METHODS = ['rfem_K0.0', 'meghna_rfem', 'attention_rollout', 'raw_attention']


def _read_chunks(folder, kind):
    files = sorted((folder / 'chunks').glob(f'{kind}_*.parquet'))
    assert files, f'no {kind} chunks in {folder}'
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def saved_scores(ds):
    """Token-level scores: raw attention, rollout and our RFEM (K = 0) from our run, Meghna's RFEM from hers.
    Raw attention and rollout are computed identically in both runs; asserted equal."""
    ours = _read_chunks(SAVED_RUNS[ds]['ours'], 'token_scores')
    meg = _read_chunks(SAVED_RUNS[ds]['meghna'], 'token_scores')
    key = ['sentence_id', 'position']
    m = ours[key + ['token', 'raw_attention', 'attention_rollout', 'rfem_K0.0']].merge(
        meg[key + ['token', 'raw_attention', 'attention_rollout', 'meghna_rfem']], on=key, suffixes=('', '_meg'),
        validate='one_to_one')
    assert len(m) == len(ours) == len(meg)
    assert (m.token == m.token_meg).all()
    for c in ['raw_attention', 'attention_rollout']:
        assert np.allclose(m[c], m[f'{c}_meg'], atol=1e-7, rtol=0), f'{ds}: {c} differs between the two runs'
    return m.drop(columns=['token_meg', 'raw_attention_meg', 'attention_rollout_meg']).sort_values(key).reset_index(drop=True)


# ---- frozen stopword list (scikit-learn ENGLISH_STOP_WORDS) ----
STOPWORDS = frozenset(ENGLISH_STOP_WORDS)
STOPWORDS_FILE = S1_DIR / 'stopwords.txt'


def freeze_stopwords():
    text = '\n'.join(sorted(STOPWORDS)) + '\n'
    if STOPWORDS_FILE.is_file():
        assert STOPWORDS_FILE.read_text(encoding='utf-8') == text, 'stopwords.txt differs from ENGLISH_STOP_WORDS'
    else:
        STOPWORDS_FILE.write_text(text, encoding='utf-8')
    return hashlib.sha256(text.encode('utf-8')).hexdigest(), len(STOPWORDS)


# ---- token groups ----
GROUPS = ['CLS', 'SEP', 'punctuation', 'function', 'content']
GROUP_LABELS = {'CLS': '[CLS]', 'SEP': '[SEP]', 'punctuation': 'Punctuation', 'function': 'Function words',
                'content': 'Content words', 'all': 'All tokens'}


def token_group_labels(tokens, word_groups_fn, is_punct_fn):
    """One label per WordPiece position. Words are built with the unchanged word_groups() (same rule as every
    method); a word is a function word if the whole (lower-cased) word is in the frozen stopword list, and all of
    its WordPieces get that label. [CLS]/[SEP] and punctuation tokens (excluded by word_groups) get their own label."""
    lab = [None] * len(tokens)
    for g in word_groups_fn(tokens):
        kind = 'function' if g['word'].lower() in STOPWORDS else 'content'
        for p in g['positions']:
            lab[p] = kind
    for j, t in enumerate(tokens):
        if t == '[CLS]':
            lab[j] = 'CLS'
        elif t == '[SEP]':
            lab[j] = 'SEP'
        elif lab[j] is None and is_punct_fn(t):
            lab[j] = 'punctuation'
    assert all(l is not None for l in lab), [t for t, l in zip(tokens, lab) if l is None]
    return lab


# ---- figure style (report/academic_report_assets, report_figures/make_agnews_appendix.py) ----
INK, MUTED = '#17263D', '#5A6475'
TEXTW = 6.3
METHOD_COLORS = {'rfem_K0.0': '#4472C4', 'meghna_rfem': '#2E8B57', 'attention_rollout': '#C98A00',
                 'raw_attention': '#A03C96', 'random_control': '#8C8C8C', 'norm_weighted': '#D2691E'}
STYLE_RC = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': '#555555', 'axes.labelcolor': INK,
            'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'axes.titlesize': 9,
            'axes.titleweight': 'bold'}


def save_figure(fig, name, plotted: pd.DataFrame):
    FIG_OUT.mkdir(exist_ok=True)
    fig.savefig(FIG_OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(FIG_OUT / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plotted.to_csv(FIG_OUT / f'{name}.csv', index=False)


def update_numbers(new: dict):
    """Merge asserted numbers into final_numbers.json (shared by all sessions)."""
    cur = json.loads(NUMBERS_JSON.read_text(encoding='utf-8')) if NUMBERS_JSON.is_file() else {}
    cur.update(new)
    tmp = NUMBERS_JSON.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(cur, indent=1, sort_keys=True), encoding='utf-8')
    os.replace(tmp, NUMBERS_JSON)
