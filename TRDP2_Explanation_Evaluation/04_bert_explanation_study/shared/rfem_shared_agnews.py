# RFEM study, AG News repeat: shared code for 01_our_rfem_agnews.ipynb and 02_meghna_rfem_agnews.ipynb.
# Byte copy of the SST-2 file bert_rfem_from_zero/shared_code/rfem_shared.py
#   (sha256 0d0eb5b079368ed1dd6ba513c69308f1d0a8dd1d3ab0ed8cb646aa4c54ace0c6)
# with AG-News-specific changes only. Every changed or added line is marked "AG NEWS CHANGE" and listed in
# CHANGES_FROM_SST2.md; shared_code/rfem_shared_agnews.diff is the full diff against the SST-2 file.
# Load it inside a notebook with:  exec(compile(SHARED.read_text(encoding="utf-8"), str(SHARED), "exec"), globals())
# (so the functions use the notebook's model, tokenizer and settings). Do not edit by hand.


# ---- verbatim from 01_our_rfem_pilot_detailed.ipynb: protocol constants ----
SEED = 42

MODEL_NAME = 'textattack/bert-base-uncased-ag-news'                # AG NEWS CHANGE

MODEL_REVISION = 'fe417ad660b1657142f66353a184dc0c7e6d2e48'       # AG NEWS CHANGE: main commit on 2026-11-02

DATASET_REPO = 'fancyzhx/ag_news'                                  # AG NEWS CHANGE

DATASET_REVISION = 'eb185aade064a813bc0b7f42de02595523103ca4'     # AG NEWS CHANGE: main commit on 2026-11-02

EXPECTED_SOURCE_SHA256 = 'f10ea65db90c9672eb2e53de9a6ed0a535150362912818013801c1e049293356'

K_VALUES = [0.0, 0.3, 0.5, 1.0]      # TRDP1 K sweep = our K-sensitivity experiment

PRIMARY_K = 0.0                      # main comparison setting (matches sigma = 0 in Meghna's functions)

DEBUG_HEAD = 0                       # zero-based index -> "Head 1" in titles

HEAD_TO_SHOW = 0

TIE_DRAWS = 5                        # random tie-break orders for tied explanation maps

RANDOM_CONTROL_DRAWS = 5             # random permutations used as a control ranking

SCORE_BATCH_SIZE = 32                # perturbed inputs per scoring batch

PROB_TOLERANCE = 1e-4                # CPU-vs-scorer probability agreement required

BOOTSTRAP_DRAWS = 2000

ALLOW_DATASET_DOWNLOAD = True        # only used when no verified local copy exists

ALLOW_MODEL_DOWNLOAD = True          # AG NEWS CHANGE: download the pinned revision once; it is then loaded with local_files_only=True


# ---- verbatim from 01_our_rfem_pilot_detailed.ipynb: data, model, evaluation, TRDP1 figures ----
def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()

def to_jsonable(obj):
    # Convert numpy/torch values and NaN to JSON-safe Python values.
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj

def json_save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def sync_device():
    if SCORE_DEVICE.type == 'cuda':
        torch.cuda.synchronize()

def source_assignment(name):
    for node in source_tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
            if isinstance(value, ast.Call) and getattr(value.func, 'id', None) == 'set':
                return set(ast.literal_eval(value.args[0]))
            return ast.literal_eval(value)
    raise KeyError(name)

# AG NEWS CHANGE (block): AG News equivalents of SST2_FILES / validate_sst2_frames / read_sst2 / verify_local_sst2 /
# download_sst2. Same pattern: Hub revision check, download into a staging folder, validate, copy, manifest.
AG_FILES = {'train': 'data/train-00000-of-00001.parquet',
            'test': 'data/test-00000-of-00001.parquet'}

EXPECTED_ROWS = {'train': 120000, 'test': 7600}

AG_CLASS_NAMES = {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}   # dataset card (README.md) of the pinned revision

EXPECTED_TEST_PER_CLASS = 1900

def validate_ag_news_frames(frames):
    problems = []
    for split, frame in frames.items():
        if list(frame.columns) != ['text', 'label']:
            problems.append(f'{split}: columns {list(frame.columns)}')
            continue
        if len(frame) != EXPECTED_ROWS[split]:
            problems.append(f'{split}: {len(frame)} rows, expected {EXPECTED_ROWS[split]}')
        if not frame['text'].map(lambda s: isinstance(s, str) and s.strip() != '').all():
            problems.append(f'{split}: empty or non-text text')
        labels = set(frame['label'].unique().tolist())
        if labels != {0, 1, 2, 3}:
            problems.append(f'{split}: labels {sorted(labels)}, expected [0, 1, 2, 3]')
        if split == 'test':
            counts = frame['label'].value_counts().sort_index().to_dict()
            if counts != {k: EXPECTED_TEST_PER_CLASS for k in range(4)}:
                problems.append(f'test: rows per class {counts}, expected {EXPECTED_TEST_PER_CLASS} each')
    return problems

def read_ag_news(folder):
    return {split: pd.read_parquet(folder / rel) for split, rel in AG_FILES.items()}

def verify_local_ag_news():
    if not AG_MANIFEST.is_file():
        return False, ['no manifest'], None
    manifest = json.loads(AG_MANIFEST.read_text(encoding='utf-8'))
    problems = []
    if manifest.get('revision') != DATASET_REVISION:
        problems.append(f"manifest revision {manifest.get('revision')} != pinned {DATASET_REVISION}")
    for split, rel in AG_FILES.items():
        path = AG_DIR / rel
        if not path.is_file():
            problems.append(f'missing {rel}')
        elif sha256_file(path) != manifest['files'][split]['sha256']:
            problems.append(f'hash mismatch for {rel}')
    if not (AG_DIR / 'README.md').is_file() or sha256_file(AG_DIR / 'README.md') != manifest.get('readme_sha256'):
        problems.append('README.md missing or changed')
    if not problems:
        problems += validate_ag_news_frames(read_ag_news(AG_DIR))
    return not problems, problems, manifest

def download_ag_news():
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(DATASET_REPO, revision=DATASET_REVISION)
    if info.sha != DATASET_REVISION:
        raise RuntimeError(f'Hub resolved {info.sha}, not the pinned {DATASET_REVISION}.')
    staging = SHARED_DIR / f'_ag_news_staging_{RUN_ID}'
    staging.mkdir(parents=True, exist_ok=False)
    for rel in [*AG_FILES.values(), 'README.md']:
        hf_hub_download(repo_id=DATASET_REPO, repo_type='dataset', filename=rel,
                        revision=DATASET_REVISION, local_dir=staging)
    problems = validate_ag_news_frames(read_ag_news(staging))
    if problems:
        raise RuntimeError(f'Downloaded files failed validation (kept for inspection in {staging}): {problems}')
    for rel in [*AG_FILES.values(), 'README.md']:
        if (AG_DIR / rel).exists():
            raise RuntimeError(f'{AG_DIR / rel} exists but could not be verified; inspect it before downloading again.')
    for rel in [*AG_FILES.values(), 'README.md']:
        (AG_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staging / rel, AG_DIR / rel)
    shutil.rmtree(staging)
    frames = read_ag_news(AG_DIR)
    manifest = dict(
        repo=DATASET_REPO, revision=DATASET_REVISION, hub_resolved_sha=info.sha,
        source_url=f'https://huggingface.co/datasets/{DATASET_REPO}/tree/{DATASET_REVISION}',
        downloaded_utc=datetime.now(timezone.utc).isoformat(), huggingface_hub=versions['huggingface_hub'],
        files={split: dict(path=rel, sha256=sha256_file(AG_DIR / rel), rows=len(frames[split]),
                           rows_per_label={int(k): int(v) for k, v in frames[split]['label'].value_counts().sort_index().items()})
               for split, rel in AG_FILES.items()},
        readme_sha256=sha256_file(AG_DIR / 'README.md'),
        label_names=AG_CLASS_NAMES,
        row_ids='zero-based row index of the pinned parquet file (AG News has no idx column)',
        text_field='text = title and description joined, used unchanged as stored')
    json_save(AG_MANIFEST, manifest)
    return manifest

def load_pretrained(local_only):
    tok = BertTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, local_files_only=local_only)
    mdl = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, output_attentions=True, attn_implementation='eager',
        local_files_only=local_only)
    return tok, mdl

CLASS_NAMES = dict(AG_CLASS_NAMES)   # AG NEWS CHANGE: names from the dataset card; label order checked on the full test split

DIRECTIONS = ('deletion_morf', 'deletion_lerf', 'insertion_morf')

METRICS = ('dauc', 'iauc', 'delta_af')

def is_punctuation_token(token):
    return all(ch in string.punctuation for ch in token)

def word_groups(tokens):
    groups = []
    for j, t in enumerate(tokens):
        if t in SPECIAL_TOKENS or is_punctuation_token(t):
            continue
        if t.startswith('##') and groups and groups[-1]['positions'][-1] == j - 1:
            groups[-1]['positions'].append(j)
            groups[-1]['word'] += t[2:]
        else:
            groups.append(dict(word=t, positions=[j]))
    return groups

def group_scores(token_scores, groups):
    v = token_scores.detach().cpu().double().numpy() if torch.is_tensor(token_scores) else np.asarray(token_scores, float)
    return np.array([v[g['positions']].sum() for g in groups], dtype=float)

def rank_groups(scores, tie_key=None):
    # Most-relevant-first order of group indices; ties broken by tie_key (default: earlier position first).
    scores = np.asarray(scores, float)
    secondary = np.arange(len(scores)) if tie_key is None else np.asarray(tie_key)
    return [int(i) for i in np.lexsort((secondary, -scores))]

def map_diagnostics(scores):
    s = np.asarray(scores, float)
    n = len(s)
    if n == 0:
        return dict(n_groups=0, status='no_content_words', arbitrary_order=True, single_word=False)
    ordered = np.sort(s)[::-1]
    values, counts = np.unique(s, return_counts=True)
    tied_cuts = int(sum(ordered[m - 1] == ordered[m] for m in range(1, n)))
    if np.all(s == 0):
        status = 'empty'
    elif len(values) == 1:
        status = 'constant'
    elif len(values) < n:
        status = 'tied'
    else:
        status = 'strict'
    return dict(n_groups=n, status=status, arbitrary_order=status in ('empty', 'constant'), single_word=n == 1,
                unique_scores=int(len(values)), largest_tie_block=int(counts.max()),
                positive_groups=int((s > 0).sum()), zero_score_share=float((s == 0).mean()),
                tied_cut_points=tied_cuts, tied_cut_fraction=tied_cuts / (n - 1) if n > 1 else float('nan'))

def curve_plan(order):
    # (direction, m, masked set, group changed at step m) for m = 0..n
    n, rev = len(order), order[::-1]
    plan = []
    for m in range(n + 1):
        plan.append(('deletion_morf', m, frozenset(order[:m]), order[m - 1] if m else None))
        plan.append(('deletion_lerf', m, frozenset(rev[:m]), rev[m - 1] if m else None))
        plan.append(('insertion_morf', m, frozenset(order[m:]), order[m - 1] if m else None))
    return plan

def curve_metrics(curve):
    out = {}
    for direction, name in [('deletion_morf', 'dauc'), ('deletion_lerf', 'lerf_auc'), ('insertion_morf', 'iauc')]:
        f = curve[curve.direction == direction].sort_values('m')
        out[name] = float(np.trapezoid(f.probability.to_numpy(), f.q.to_numpy()))
    out['delta_af'] = out['lerf_auc'] - out['dauc']
    return out

def masked_input_ids(input_ids, groups, masked_groups):
    ids = input_ids.clone()
    positions = [p for g in sorted(masked_groups) for p in groups[g]['positions']]
    if positions:
        ids[positions] = MASK_ID
    return ids

@torch.no_grad()
def score_inputs(id_list):
    out = []
    for start in range(0, len(id_list), SCORE_BATCH_SIZE):
        batch = torch.stack(id_list[start:start + SCORE_BATCH_SIZE]).to(SCORE_DEVICE)
        logits_ = scorer(input_ids=batch, attention_mask=torch.ones_like(batch),
                         token_type_ids=torch.zeros_like(batch), output_attentions=False).logits
        out.append(logits_.float().softmax(-1).cpu())
    return torch.cat(out).double().numpy()

def sentence_seed(sid):
    return int(hashlib.sha256(f'{SEED}:{sid}'.encode()).hexdigest()[:16], 16)

def evaluate_sentence(r):
    sid, c = r['sid'], r['prediction']
    groups = word_groups(r['tokens'])
    n = len(groups)
    base = dict(sentence_id=sid, n_groups=n, n_tokens=len(r['tokens']), target_class=c,
                gold_label=r['label'], p_original_cpu=float(r['probabilities'][c]))
    diags, scores_by_method = [], {}
    for method, token_values in explanation_token_scores(r).items():
        u = group_scores(token_values, groups)
        scores_by_method[method] = u
        diags.append({**base, 'method': method, 'family': 'explanation', **map_diagnostics(u),
                      'group_scores': ' '.join(f'{x:.9g}' for x in u)})
    if n == 0:
        return dict(metrics=pd.DataFrame(), curves=pd.DataFrame(), perturbations=pd.DataFrame(),
                    diagnostics=pd.DataFrame(diags), timing=dict(sentence_id=sid, scoring_s=0.0, unique_inputs=0))
    seed = sentence_seed(sid)
    rng_tie, rng_ctl = np.random.default_rng([SEED, seed, 1]), np.random.default_rng([SEED, seed, 2])
    tie_keys = [rng_tie.permutation(n) for _ in range(TIE_DRAWS)]
    orders = []
    for d in diags:
        u = scores_by_method[d['method']]
        orders.append((d['method'], 'explanation', 'position_ties', rank_groups(u)))
        if d['status'] != 'strict':
            orders += [(d['method'], 'explanation', f'random_ties_{t}', rank_groups(u, key)) for t, key in enumerate(tie_keys)]
    orders += [('random_control', 'control', f'permutation_{t}', [int(i) for i in rng_ctl.permutation(n)])
               for t in range(RANDOM_CONTROL_DRAWS)]
    orders += [('position_left_to_right', 'control', 'fixed', list(range(n))),
               ('position_right_to_left', 'control', 'fixed', list(range(n))[::-1])]

    seq_index, plan_rows = {}, []
    for method, family, order_id, order in orders:
        for direction, m, masked, changed in curve_plan(order):
            seq_id = seq_index.setdefault(masked, len(seq_index))
            plan_rows.append(dict(sentence_id=sid, method=method, family=family, order_id=order_id, direction=direction,
                                  m=m, q=m / n, seq_id=seq_id, changed_group=changed,
                                  changed_word=groups[changed]['word'] if changed is not None else '',
                                  order=' '.join(map(str, order))))
    masked_sets = sorted(seq_index, key=seq_index.get)
    id_list = [masked_input_ids(r['input_ids'], groups, s) for s in masked_sets]
    sync_device(); t0 = time.perf_counter()
    probs = score_inputs(id_list)
    sync_device(); scoring_s = time.perf_counter() - t0

    original_seq, baseline_seq = seq_index[frozenset()], seq_index[frozenset(range(n))]
    p_original = float(probs[original_seq, c])
    gap = abs(p_original - float(r['probabilities'][c]))
    assert gap < PROB_TOLERANCE, f'{sid}: scorer and CPU model disagree by {gap:.2e}'

    perturbations = pd.DataFrame(dict(
        sentence_id=sid, seq_id=range(len(masked_sets)),
        n_masked_groups=[len(s) for s in masked_sets],
        masked_groups=[' '.join(map(str, sorted(s))) for s in masked_sets],
        masked_words=[' | '.join(groups[g]['word'] for g in sorted(s)) for s in masked_sets],
        decoded_input=[tokenizer.decode(ids.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
                       for ids in id_list],
        input_ids=[' '.join(map(str, ids.tolist())) for ids in id_list],
        **{f'p_class{k}': probs[:, k] for k in range(probs.shape[1])},   # AG NEWS CHANGE: p_class0..p_class3
        p_target=probs[:, c], predicted_class=probs.argmax(1)))
    curves = pd.DataFrame(plan_rows)
    curves['probability'] = probs[curves.seq_id.to_numpy(), c]

    diag_by_method = {d['method']: d for d in diags}
    metric_rows = []
    for (method, family, order_id), f in curves.groupby(['method', 'family', 'order_id'], sort=False):
        row = {**base, 'method': method, 'family': family, 'order_id': order_id, **curve_metrics(f),
               'p_original': p_original, 'p_all_masked': float(probs[baseline_seq, c]), 'cpu_scorer_gap': gap}
        if method in diag_by_method:
            row.update({k: diag_by_method[method][k] for k in ('status', 'arbitrary_order', 'single_word',
                                                               'tied_cut_fraction', 'zero_score_share', 'positive_groups')})
        else:
            row.update(status='control', arbitrary_order=False, single_word=n == 1)
        metric_rows.append(row)
    timing = dict(sentence_id=sid, n_tokens=len(r['tokens']), n_groups=n, scoring_s=scoring_s,
                  unique_inputs=len(masked_sets), requested_inputs=len(plan_rows), **r['timing'],
                  **{f'runtime_{k}_s': v for k, v in explanation_runtime(r['timing']).items()})
    if SCORE_DEVICE.type == 'cuda':
        timing.update(peak_gpu_allocated_MiB=torch.cuda.max_memory_allocated() / 2 ** 20,
                      peak_gpu_reserved_MiB=torch.cuda.max_memory_reserved() / 2 ** 20)
    return dict(metrics=pd.DataFrame(metric_rows), curves=curves, perturbations=perturbations,
                diagnostics=pd.DataFrame(diags), timing=timing)

def collapse_metrics(metric_df):
    # One row per (sentence, method): tie-draw and permutation repeats are averaged within the sentence first.
    rows = []
    for (sid, method), f in metric_df.groupby(['sentence_id', 'method'], sort=False):
        first = f.iloc[0]
        row = dict(sentence_id=sid, method=method, family=first.family, n_groups=int(first.n_groups),
                   status=first.status, arbitrary_order=bool(first.arbitrary_order), single_word=bool(first.single_word),
                   tied_cut_fraction=first.get('tied_cut_fraction', np.nan), zero_score_share=first.get('zero_score_share', np.nan),
                   gold_label=first.gold_label, target_class=int(first.target_class))
        for metric in METRICS:
            if first.family == 'explanation':
                pos = float(f.loc[f.order_id == 'position_ties', metric].iloc[0])
                rnd = f.loc[f.order_id.str.startswith('random_ties'), metric]
                row[f'{metric}_position_ties'] = pos
                row[metric] = float(rnd.mean()) if len(rnd) else pos
                row[f'{metric}_tie_spread'] = float(f[metric].max() - f[metric].min())
            else:
                row[metric] = float(f[metric].mean())
                row[f'{metric}_tie_spread'] = float(f[metric].max() - f[metric].min()) if method == 'random_control' else 0.0
        row['evaluable'] = (not row['arbitrary_order']) and (not row['single_word']) and row['n_groups'] >= 2
        rows.append(row)
    return pd.DataFrame(rows)

def analyse_sentence(sid, text, label=None, keep_detail=False):
    n_tokens = len(tokenizer(text)['input_ids'])
    if n_tokens > model.config.max_position_embeddings:
        raise ValueError(f'{sid}: {n_tokens} tokens exceed the 512-token limit; not truncated.')
    timing, log = {}, io.StringIO()
    with contextlib.redirect_stdout(log):
        t0 = time.perf_counter()
        tokens_, attn_all_, logits_, outputs_ = get_attentions(text)
        timing['forward_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        last_mean_ = outputs_.attentions[-1].squeeze(0).mean(dim=0)
        timing['raw_attention_readout_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        standard_, standard_debug_ = attention_rollout(outputs_.attentions)
        timing['standard_rollout_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rolled_, head_debug_ = rfem_per_head_rollout(outputs_.attentions, debug_head=DEBUG_HEAD)
        timing['rfem_per_head_rollout_s'] = time.perf_counter() - t0
        result_by_k = {}
        for k in K_VALUES:
            print(f'\n--- K = {k} ---')
            t0 = time.perf_counter()
            masks_, means_, stds_, thresholds_ = rfem_k_sigma_filter(rolled_, k=k)
            agg_, weights_ = rfem_aggregate_heads_weighted(masks_, rolled_)
            cls_row_, shown_, shown_tokens_ = rfem_extract_token_relevance(agg_, tokens_)
            timing[f'rfem_filter_aggregate_readout_K{k}_s'] = time.perf_counter() - t0
            result_by_k[k] = dict(masks=masks_, means=means_, stds=stds_, thresholds=thresholds_, F=agg_,
                                  weights=weights_, cls_row=cls_row_, shown=shown_, shown_tokens=shown_tokens_)
    T_ = len(tokens_)
    assert attn_all_.shape == (12, 12, T_, T_) and torch.isfinite(attn_all_).all()
    attention_row_error = float((attn_all_.sum(-1) - 1).abs().max())
    rolled_row_error = float((rolled_.sum(-1) - 1).abs().max())
    assert attention_row_error < 1e-5 and rolled_row_error < 1e-4, (attention_row_error, rolled_row_error)
    for k, d in result_by_k.items():
        assert set(torch.unique(d['masks']).tolist()) <= {0.0, 1.0}
        assert torch.equal(d['masks'], (rolled_ >= d['thresholds'][:, None, None]).to(rolled_.dtype))
        assert torch.equal(d['F'], (d['weights'][:, None, None] * d['masks']).sum(0))
        assert torch.allclose(d['means'], torch.full_like(d['means'], 1 / T_), atol=1e-6)
    probs_ = logits_.softmax(-1)[0].detach()
    r = dict(sid=sid, text=text, label=label, tokens=tokens_, input_ids=tokenizer(text, return_tensors='pt')['input_ids'][0],
             probabilities=probs_, prediction=int(probs_.argmax()), raw_cls=last_mean_[0].clone(),
             standard_cls=standard_[0].clone(), weights=result_by_k[K_VALUES[0]]['weights'].clone(),
             rfem_cls={k: d['cls_row'].clone() for k, d in result_by_k.items()},
             attention_row_error=attention_row_error, rolled_row_error=rolled_row_error,
             timing=timing, source_log=log.getvalue())
    if keep_detail:
        r.update(attention=attn_all_, last_mean=last_mean_, standard=standard_, rolled=rolled_,
                 head_debug=head_debug_, by_k=result_by_k)
    return r

def explanation_runtime(timing):
    out = {'raw_attention': timing['forward_s'] + timing['raw_attention_readout_s'],
           'attention_rollout': timing['forward_s'] + timing['standard_rollout_s']}
    for k in K_VALUES:
        out[f'rfem_K{k}'] = timing['forward_s'] + timing['rfem_per_head_rollout_s'] + timing[f'rfem_filter_aggregate_readout_K{k}_s']
    return out

def rfem_map_diagnostics(r):
    # Compact per-K diagnostics of the token map (special-token mass, empty content maps, distinct values).
    toks = r['tokens']
    special = [i for i, t in enumerate(toks) if t in SPECIAL_TOKENS]
    content = [i for i, t in enumerate(toks) if t not in SPECIAL_TOKENS and t not in PUNCT_SET]
    rows = []
    for k, s in r['rfem_cls'].items():
        total = float(s.sum())
        c = s[content]
        rows.append(dict(sentence_id=r['sid'], K=k, tokens=len(toks), content_tokens=len(content),
                         content_tokens_positive=int((c > 0).sum()),
                         content_retained_fraction=float((c > 0).float().mean()) if len(content) else float('nan'),
                         distinct_content_values=int(len(torch.unique(c))) if len(content) else 0,
                         empty_content_map=bool(len(content) and (c == 0).all()),
                         cls_self_score=float(s[0]), special_mass_share=float(s[special].sum()) / total if total > 0 else float('nan')))
    return rows

DPI       = 200

FONT_SZ   = 26

TITLE_SZ  = 28

SUPTI_SZ  = 32

TICK_SZ   = 22

ANNOT_SZ  = 12

MATRIX_CMAP = plt.cm.Reds.resampled(9)

_slug_re = re.compile(r"[^A-Za-z0-9._-]+")

def axis_labels(tokens):
    return [f'{i}:{t}' for i, t in enumerate(tokens)]   # position prefix keeps repeated words apart

def _slugify(s: str) -> str:
    s = _slug_re.sub("_", s).strip("_")
    return s[:140]

def save_fig_pdf(fig, name: str):
    # ADAPTED from TRDP1: same PdfPages PDF, plus a PNG copy; paths are logged rather than printed.
    _CURRENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = _CURRENT_OUT_DIR / f"{_slugify(name)}.pdf"
    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    if EXPORT_PNG:
        fig.savefig(path.with_suffix('.png'), dpi=DPI)
    plt.close(fig)
    FIGURE_LOG.append(dict(folder=_CURRENT_OUT_DIR.name, name=path.stem))

def save_matrix_csv(matrix, labels, name):
    matrix = matrix.detach().cpu().numpy() if isinstance(matrix, torch.Tensor) else np.asarray(matrix)
    idx = labels if len(set(labels)) == len(labels) else axis_labels(labels)
    pd.DataFrame(matrix, index=idx, columns=idx).to_csv(_CURRENT_OUT_DIR / f'{_slugify(name)}.csv', float_format='%.10g')

def save_vector_csv(values, labels, name, value_name='value'):
    values = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    pd.DataFrame({'position_or_label': list(labels), value_name: values}).to_csv(
        _CURRENT_OUT_DIR / f'{_slugify(name)}.csv', index=False, float_format='%.10g')

def plot_k_sweep_importance_corrected(sid, label, text, tokens, scores_by_k, k_values, predicted_class,
                                      predicted_probability, save_name=None):
    clean   = [(i, t) for i, t in enumerate(tokens)
               if t not in SPECIAL_TOKENS and t not in PUNCT_SET]
    c_lbls  = [f"{i}: {t}" for (i, t) in clean]
    c_idxs  = [i for (i, _) in clean]
    color   = CLASS_COLORS[CLASS_NAMES[predicted_class]]   # AG NEWS CHANGE: colour by class name (SST-2: green if class 1 else red)
    sent_str = (f"model predicts {CLASS_NAMES[predicted_class].upper()} (p = {predicted_probability:.4f})"
                + (f"   |   reference label: {label}" if label is not None else ""))
    shown_text = text if len(text) <= 110 else text[:107] + "..."

    h_fig = max(8, len(c_lbls) * 0.55 + 3)
    fig, axes = plt.subplots(1, len(k_values), figsize=(9 * len(k_values), h_fig), squeeze=False)

    for ax, K in zip(axes[0], k_values):
        vals    = [float(scores_by_k[K][i]) for i in c_idxs]
        max_val = max(vals) if vals and max(vals) > 0 else 1.0
        bars    = ax.barh(c_lbls, vals, color=color,
                          edgecolor="white", linewidth=0.6, height=0.7)
        ax.set_title(f"K = {K}", fontsize=TITLE_SZ + 2, fontweight="bold", pad=12)
        ax.set_xlabel("Importance score", fontsize=FONT_SZ)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_xlim(0, max_val * 1.35 + 0.04)
        for bar, v in zip(bars, vals):
            if v > 1e-4:
                ax.text(v + max_val * 0.015,
                        bar.get_y() + bar.get_height() / 2,
                        f"{v:.3f}", va="center",
                        fontsize=TICK_SZ - 2, fontweight="bold")
        survived = sum(1 for v in vals if v > 0)
        ax.text(0.97, 0.02, f"{survived} / {len(vals)} tokens survive",
                transform=ax.transAxes, ha="right",
                fontsize=TICK_SZ - 2, color="dimgray", style="italic")

    fig.suptitle(
        f"{sid}  —  Our RFEM token importance (binary K-sigma masks, weighted heads)\n"
        f"{sent_str}   |   \"{shown_text}\"",
        fontsize=SUPTI_SZ - 2, fontweight="bold", y=1.02
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if save_name:
        save_fig_pdf(fig, save_name)
    return fig

def export_trdp1_figures(r, label_text):
    global _CURRENT_OUT_DIR
    sid, tokens_, T_ = r['sid'], r['tokens'], len(r['tokens'])
    _CURRENT_OUT_DIR = FIG_DIR / sid
    _CURRENT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f'{sid} [{label_text}]'

    def matrix(m, name, title, **kw):
        plot_matrix_heatmap(m, labels=tokens_, title=title, save_name=name, **kw)
        save_matrix_csv(m, tokens_, name)

    def bar(values, labels, name, title, ylabel, color):
        plot_token_bar(values, labels, title=title, ylabel=ylabel, color=color, save_name=name)
        save_vector_csv(values, labels, name)

    # Method 1: vanilla attention (layer 1 head 1, as hard-coded in TRDP1; and last-layer mean)
    l1h1 = r['attention'][0, 0]
    matrix(l1h1, f'{sid}_M1_vanilla_L1H1_matrix', f'{tag} — Vanilla attention  (Layer 1, Head 1)')
    bar(l1h1[0], axis_labels(tokens_), f'{sid}_M1_vanilla_L1H1_cls_bar',
        f'{tag} — Vanilla attention CLS row  (Layer 1, Head 1)', 'Attention weight', '#1f77b4')
    matrix(r['last_mean'], f'{sid}_M1_vanilla_matrix', f'{tag} — Last-layer mean attention')
    bar(r['last_mean'][0], axis_labels(tokens_), f'{sid}_M1_vanilla_cls_bar',
        f'{tag} — Vanilla attention CLS row', 'Attention weight', '#1f77b4')
    # Method 2: standard rollout
    matrix(r['standard'], f'{sid}_M2_rollout_matrix', f'{tag} — Standard attention rollout')
    bar(r['standard'][0], axis_labels(tokens_), f'{sid}_M2_rollout_cls_bar',
        f'{tag} — Standard rollout CLS row', 'Rollout relevance', '#1f77b4')
    # Method 3, step 1: debug-head layer-1 stages and final per-head rollouts
    step = r['head_debug'][0]
    matrix(step['A_raw'], f'{sid}_M3_step1_Araw_h{DEBUG_HEAD + 1}_L1',
           f'{sid} Step 1 — Raw attention  (Head {DEBUG_HEAD + 1}, Layer 1)')
    matrix(step['A_plus_I'], f'{sid}_M3_step1_AplusI_h{DEBUG_HEAD + 1}_L1',
           f'{sid} Step 1 — After adding Identity  (Head {DEBUG_HEAD + 1}, Layer 1)')
    matrix(step['A_norm'], f'{sid}_M3_step1_Anorm_h{DEBUG_HEAD + 1}_L1',
           f'{sid} Step 1 — Row-normalised  (Head {DEBUG_HEAD + 1}, Layer 1)')
    matrix(r['rolled'][HEAD_TO_SHOW], f'{sid}_M3_step1_final_rollout_h{HEAD_TO_SHOW + 1}',
           f'{sid} Step 1 — Final per-head rollout  (Head {HEAD_TO_SHOW + 1})')
    stats = [(float(m.mean()), float(m.std(unbiased=False))) for m in r['rolled']]
    fig = plot_all_head_matrices(r['rolled'], stats, tokens_, title_prefix=f'{sid} ({label_text})')
    fig.suptitle(f'{sid} ({label_text})  —  All 12 Per-Head Rolled-Out Attention Matrices\n'
                 r'$R_h = N_h^{(12)} \cdots N_h^{(1)},\quad N_h^{(l)} = \mathrm{RowNorm}(A_h^{(l)} + I)$',
                 fontsize=SUPTI_SZ, fontweight='bold', y=1.00)                    # corrected formula
    save_fig_pdf(fig, f'{sid}_M3_step1_all12heads_grid')
    for hh in range(12):
        mu_h, sig_h = stats[hh]
        matrix(r['rolled'][hh], f'{sid}_M3_step1_head{hh + 1:02d}_matrix',
               f'{sid} Step 1 — Per-head rollout  (Head {hh + 1})\n$\\mu = {mu_h:.5f}$     $\\sigma = {sig_h:.6f}$',
               show_stats=False)
    # Display-filtered vanilla and rollout bars (as TRDP1 M4)
    keep_idx = [i for i, t in enumerate(tokens_) if t not in SPECIAL_TOKENS and t not in PUNCT_SET]
    keep_lbl = [tokens_[i] for i in keep_idx]
    bar(r['last_mean'][0][keep_idx], keep_lbl, f'{sid}_M4_vanilla_filtered_cls_bar',
        f'{tag} — Raw attention CLS row  (filtered tokens)', 'Attention weight', '#ff7f0e')
    bar(r['standard'][0][keep_idx], keep_lbl, f'{sid}_M4_rollout_filtered_cls_bar',
        f'{tag} — Standard rollout CLS row  (filtered tokens)', 'Rollout relevance', '#1f77b4')
    # Added: head weights (independent of K)
    bar(r['weights'], [f'H{hh + 1}' for hh in range(12)], f'{sid}_M3_step3_head_weights',
        f'{sid} Step 3 — Head weights  $w_h = \\max_{{i,j}} R_h(i,j)$', 'Head weight', '#9467bd')
    non_special = np.array([i for i, t in enumerate(tokens_) if t not in SPECIAL_TOKENS])
    stat_rows = []
    for K in K_VALUES:
        d = r['by_k'][K]
        mat_h = r['rolled'][HEAD_TO_SHOW].numpy()
        plot_value_histogram(mat_h[np.ix_(non_special, non_special)].flatten(), mu=d['means'][HEAD_TO_SHOW].item(),
                             threshold=d['thresholds'][HEAD_TO_SHOW].item(), K=K,
                             title=(f'{sid} Step 2 — Head {HEAD_TO_SHOW + 1} rollout distribution  (K={K})'
                                    f'\n([CLS] / [SEP] / [PAD] excluded; threshold from the full matrix)'),
                             save_name=f'{sid}_M3_step2_hist_h{HEAD_TO_SHOW + 1}_K{K}')
        plot_value_histogram(mat_h.flatten(), mu=d['means'][HEAD_TO_SHOW].item(),
                             threshold=d['thresholds'][HEAD_TO_SHOW].item(), K=K,
                             title=(f'{sid} Step 2 — Head {HEAD_TO_SHOW + 1}: all $T^2$ entries used for the threshold  (K={K})'),
                             save_name=f'{sid}_M3_step2_hist_full_h{HEAD_TO_SHOW + 1}_K{K}')
        matrix(d['masks'][HEAD_TO_SHOW], f'{sid}_M3_step2_mask_h{HEAD_TO_SHOW + 1}_K{K}',
               f'{sid} Step 2 — Head {HEAD_TO_SHOW + 1} binary K-sigma mask (1 = kept)  (K={K})')
        plot_rfem_sparsity_per_head(d['masks'], title=f'{sid} Step 2 — Mask sparsity per head  (K={K}; labels = entries kept)',
                                    save_name=f'{sid}_M3_step2_sparsity_K{K}')
        save_vector_csv([int(m.sum()) for m in d['masks']], [f'H{hh + 1}' for hh in range(12)],
                        f'{sid}_M3_step2_sparsity_K{K}', 'entries_kept')
        matrix(d['F'], f'{sid}_M3_step3_agg_weighted_K{K}',
               f'{sid} Step 3 — Weighted aggregated map  $F=\\sum_h w_h B_h$  (K={K})')
        bar(d['shown'], d['shown_tokens'], f'{sid}_M4_rfem_filtered_cls_bar_K{K}',
            f'{tag} — Our RFEM CLS row, display-filtered tokens  (K={K})', 'Relevance score', '#2ca02c')
        bar(d['cls_row'], axis_labels(tokens_), f'{sid}_M4_rfem_full_cls_bar_K{K}',
            f'{tag} — Our RFEM CLS row incl. special tokens  (K={K})', 'Relevance score', '#2ca02c')
        for hh in range(12):
            stat_rows.append(dict(sentence_id=sid, K=K, head=hh + 1, mu=float(d['means'][hh]),
                                  sigma_population=float(d['stds'][hh]), threshold=float(d['thresholds'][hh]),
                                  weight=float(d['weights'][hh]), kept=int(d['masks'][hh].sum()), total=T_ * T_,
                                  kept_in_cls_row=int(d['masks'][hh, 0].sum())))
    plot_k_sweep_importance_corrected(sid, label_text, r['text'], tokens_, {k: r['rfem_cls'][k] for k in K_VALUES},
                                      K_VALUES, r['prediction'], float(r['probabilities'][r['prediction']]),
                                      save_name=f'{sid}_M3_step4_K_sweep_importance')
    pd.DataFrame([[f'{i}:{t}', *[float(r['rfem_cls'][k][i]) for k in K_VALUES]] for i, t in enumerate(tokens_)],
                 columns=['token', *[f'K={k}' for k in K_VALUES]]).to_csv(
        _CURRENT_OUT_DIR / f'{sid}_M3_step4_K_sweep_importance.csv', index=False, float_format='%.10g')
    pd.DataFrame(stat_rows).to_csv(_CURRENT_OUT_DIR / f'{sid}_head_statistics.csv', index=False, float_format='%.10g')
    (_CURRENT_OUT_DIR / f'{sid}_original_function_printout.txt').write_text(r['source_log'], encoding='utf-8')
    np.savez_compressed(_CURRENT_OUT_DIR / f'{sid}_matrices.npz', tokens=np.array(tokens_),
                        attention=r['attention'].numpy(), standard_rollout=r['standard'].numpy(),
                        per_head_rollout=r['rolled'].numpy(), head_weights=r['weights'].numpy(),
                        **{f'masks_K{k}': r['by_k'][k]['masks'].numpy() for k in K_VALUES},
                        **{f'F_K{k}': r['by_k'][k]['F'].numpy() for k in K_VALUES})
    return pd.DataFrame(stat_rows)


# ---- verbatim from 01b_our_rfem_full_dataset.ipynb: checkpoints, watchdog, bootstrap ----
CHUNK_SIZE = 200                     # rows per checkpoint file

AUDIT_TRAIN_SAMPLE = 500             # training rows whose full perturbation audit is saved

AUDIT_TEST_SAMPLE = 200

TEMP_LIMIT_C = 90.0                  # stop the run when any monitored temperature reaches this value

TEMP_POLL_SECONDS = 10               # how often sensors are read (background thread)

SENSOR_FAILURE_LIMIT = 6             # stop if no sensor can be read this many polls in a row (fail-safe)

ALLOW_RUN_WITHOUT_SENSORS = False    # refuse to start if no temperature sensor is readable

PS_SENSOR_SCRIPT = r'''
$zone = $null
try {
  $z = Get-CimInstance -Namespace root/cimv2 -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation -ErrorAction Stop
  $zone = ($z | ForEach-Object { if ($_.HighPrecisionTemperature) { $_.HighPrecisionTemperature / 10.0 - 273.15 } else { $_.Temperature - 273.15 } } | Measure-Object -Maximum).Maximum
} catch {}
$cpu = $null
foreach ($ns in 'root/LibreHardwareMonitor', 'root/OpenHardwareMonitor') {
  try {
    $s = Get-CimInstance -Namespace $ns -ClassName Sensor -ErrorAction Stop | Where-Object { $_.SensorType -eq 'Temperature' -and $_.Identifier -like '*cpu*' }
    if ($s) { $cpu = ($s | Measure-Object -Property Value -Maximum).Maximum; break }
  } catch {}
}
@{acpi_zone_c = $zone; cpu_lhm_c = $cpu} | ConvertTo-Json -Compress
'''

class ThermalStop(RuntimeError):
    pass

class ThermalWatchdog:
    def __init__(self, limit_c, poll_seconds, trip_consecutive, failure_limit, log_path):
        self.limit_c, self.poll_seconds = limit_c, poll_seconds
        self.trip_consecutive, self.failure_limit = trip_consecutive, failure_limit
        self.log_path = Path(log_path)
        self.stop_event, self._halt = threading.Event(), threading.Event()
        self.reason, self.latest, self.peak = None, {}, {}
        self._hot, self._failures, self._thread, self._nvml = 0, 0, None, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception:
            self._nvml = None

    def _gpu_c(self):
        if self._nvml is not None:
            try:
                pynvml, handle = self._nvml
                return float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10)
            return float(out.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def _windows_c(self):
        try:
            out = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', PS_SENSOR_SCRIPT],
                                 capture_output=True, text=True, timeout=20,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            data = json.loads(out.stdout.strip() or '{}')
            return {k: (float(v) if v is not None else None) for k, v in data.items()}
        except Exception:
            return {'acpi_zone_c': None, 'cpu_lhm_c': None}

    def read(self):
        readings = {'gpu_c': self._gpu_c(), **self._windows_c()}
        readings = {k: (round(v, 1) if v is not None else None) for k, v in readings.items()}
        return dict(time_utc=datetime.now(timezone.utc).isoformat(), **readings)

    def _check(self, reading):
        values = {k: v for k, v in reading.items() if k != 'time_utc' and v is not None}
        self.latest = reading
        for k, v in values.items():
            self.peak[k] = max(self.peak.get(k, -1e9), v)
        new_file = not self.log_path.is_file()
        pd.DataFrame([reading]).to_csv(self.log_path, mode='a', header=new_file, index=False)
        if not values:
            self._failures += 1
            if self._failures >= self.failure_limit:
                self.reason = f'no temperature sensor readable for {self._failures} consecutive polls (fail-safe)'
                self.stop_event.set()
            return
        self._failures = 0
        hottest_name, hottest = max(values.items(), key=lambda kv: kv[1])
        self._hot = self._hot + 1 if hottest >= self.limit_c else 0
        if self._hot >= self.trip_consecutive:
            self.reason = f'{hottest_name} = {hottest:.1f} C reached the limit of {self.limit_c:.1f} C'
            self.stop_event.set()

    def _loop(self):
        while not self._halt.is_set():
            self._check(self.read())
            self._halt.wait(self.poll_seconds)

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._halt.clear()
            self._thread = threading.Thread(target=self._loop, name='thermal-watchdog', daemon=True)
            self._thread.start()

    def stop(self):
        self._halt.set()

    def tripped(self):
        return self.stop_event.is_set()

    def status_text(self):
        r = self.latest
        parts = [f'{k[:-2]} {r[k]:.0f}C' for k in ('gpu_c', 'cpu_lhm_c', 'acpi_zone_c') if r.get(k) is not None]
        return ' | '.join(parts) or 'no sensor'

def to_bool(series):
    return series.map(lambda v: str(v).lower() in ('true', '1')) if series.dtype == object else series.fillna(False).astype(bool)

def split_dir(split):
    d = OUT / split
    (d / 'chunks').mkdir(parents=True, exist_ok=True)
    return d

def audit_ids_for(split, frame):
    if split in ('main', 'test_full', 'pilot'):   # AG NEWS CHANGE: these play the role of SST-2 validation (all rows audited)
        return set(frame.sentence_id)
    size = {'train': AUDIT_TRAIN_SAMPLE, 'test': AUDIT_TEST_SAMPLE}[split]
    if size <= 0:
        return set()
    rng = np.random.default_rng([SEED, 9, len(split)])
    return set(frame.sentence_id.to_numpy()[np.sort(rng.choice(len(frame), size=min(size, len(frame)), replace=False))])

def completed_ids(split):
    # Rows that finished successfully; failed rows are retried on resume.
    files = sorted((split_dir(split) / 'chunks').glob('timing_*.parquet'))
    if not files:
        return set()
    t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    failed = to_bool(t['failed']) if 'failed' in t else pd.Series(False, index=t.index)
    return set(t.loc[~failed, 'sentence_id'])

def write_chunk(split, buffers):
    if not buffers['timing']:
        return
    d = split_dir(split) / 'chunks'
    seq = len(list(d.glob('timing_*.parquet')))
    for kind, frames in buffers.items():
        if frames:
            frame = pd.concat([f if isinstance(f, pd.DataFrame) else pd.DataFrame(f) for f in frames], ignore_index=True)
            for col in frame.columns:   # mixed object columns (e.g. labels as int/str) are stored as text
                if frame[col].dtype == object:
                    frame[col] = frame[col].map(lambda v: v if v is None or isinstance(v, str) else str(v))
            frame.to_parquet(d / f'{kind}_{seq:05d}.parquet', index=False)
    for frames in buffers.values():
        frames.clear()

def load_split(split, kind):
    files = sorted((OUT / split / 'chunks').glob(f'{kind}_*.parquet'))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()

def bootstrap_ci_batched(values, seed_offset=0, batch=100):
    x = np.asarray(values, float)
    if len(x) == 0:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng([SEED, 7, seed_offset])
    means = np.concatenate([x[rng.integers(0, len(x), size=(min(batch, BOOTSTRAP_DRAWS - b), len(x)))].mean(1)
                            for b in range(0, BOOTSTRAP_DRAWS, batch)])
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


# ---- written for the v2 notebooks (run loop, summaries and report-style plots) ----
TEMP_TRIP_SECONDS = 60                                     # stop only if >= TEMP_LIMIT_C for one minute
TEMP_TRIP_CONSECUTIVE = max(1, math.ceil(TEMP_TRIP_SECONDS / TEMP_POLL_SECONDS))
TEMP_LIMITS_C = {'gpu_c': 90.0, 'acpi_zone_c': 95.0, 'cpu_lhm_c': 95.0}   # per-sensor stop limits


class SensorLimitWatchdog(ThermalWatchdog):
    # Same sensors, polling and log as ThermalWatchdog; each sensor has its own limit (limit_c is a dict) and the run
    # stops when one sensor stays at or above its limit for trip_consecutive readings in a row.
    def _check(self, reading):
        values = {k: v for k, v in reading.items() if k != 'time_utc' and v is not None}
        self.latest = reading
        for k, v in values.items():
            self.peak[k] = max(self.peak.get(k, -1e9), v)
        new_file = not self.log_path.is_file()
        pd.DataFrame([reading]).to_csv(self.log_path, mode='a', header=new_file, index=False)
        if not values:
            self._failures += 1
            if self._failures >= self.failure_limit:
                self.reason = f'no temperature sensor readable for {self._failures} consecutive polls (fail-safe)'
                self.stop_event.set()
            return
        self._failures = 0
        self._hot_by = getattr(self, '_hot_by', {})
        for k, v in values.items():
            self._hot_by[k] = self._hot_by.get(k, 0) + 1 if v >= self.limit_c.get(k, TEMP_LIMIT_C) else 0
        for k, n in self._hot_by.items():
            if n >= self.trip_consecutive:
                self.reason = (f'{k} = {values.get(k, float("nan")):.1f} C stayed at or above its limit of '
                               f'{self.limit_c.get(k, TEMP_LIMIT_C):.1f} C for {n} readings')
                self.stop_event.set()
                break
TRDP1_RC = {"font.size": FONT_SZ, "axes.titlesize": TITLE_SZ, "axes.labelsize": FONT_SZ, "xtick.labelsize": TICK_SZ,
            "ytick.labelsize": TICK_SZ, "legend.fontsize": FONT_SZ, "figure.dpi": DPI, "savefig.dpi": DPI, "savefig.bbox": "tight"}
DEFAULT_RC = {k: v for k, v in matplotlib.rcParamsDefault.items() if k not in ('backend', 'backend_fallback', 'interactive')}
METHOD_LABELS = {'raw_attention': 'Raw attention (last layer)', 'attention_rollout': 'Standard rollout',
                 'rfem_K0.0': 'Our RFEM (K = 0)', 'rfem_K0.3': 'Our RFEM (K = 0.3)', 'rfem_K0.5': 'Our RFEM (K = 0.5)',
                 'rfem_K1.0': 'Our RFEM (K = 1.0)', 'meghna_rfem': "Meghna's RFEM", 'random_control': 'Random words',
                 'position_left_to_right': 'Left-to-right order', 'position_right_to_left': 'Right-to-left order'}
METHOD_COLORS = {'raw_attention': '#7030A0', 'attention_rollout': '#ED7D31', 'rfem_K0.0': '#4472C4', 'rfem_K0.3': '#6F93D6',
                 'rfem_K0.5': '#2F5597', 'rfem_K1.0': '#1F3864', 'meghna_rfem': '#2E8B57', 'random_control': '#8A8F98',
                 'position_left_to_right': '#BFBFBF', 'position_right_to_left': '#595959'}
METRIC_TITLES = {'dauc': 'Deletion AUC\n(mask the top words first - lower is better)',
                 'iauc': 'Insertion AUC\n(restore the top words first - higher is better)',
                 'delta_af': 'Deletion LeRF - MoRF difference $\\Delta A^F$\n(higher is better)'}
DIRECTION_TITLES = {'deletion_morf': 'Deletion, most relevant first\n(faster drop = better)',
                    'deletion_lerf': 'Deletion, least relevant first\n(slower drop = better)',
                    'insertion_morf': 'Insertion, most relevant first\n(faster rise = better)'}


def load_definitions(path, names):
    # Execute the exact text of named top-level defs/classes/assignments from a .py file in the caller's namespace.
    text = Path(path).read_text(encoding='utf-8-sig')
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name, start = node.name, min([node.lineno] + [d.lineno for d in node.decorator_list])
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, start = node.targets[0].id, node.lineno
        else:
            continue
        if name in names:
            found.setdefault(name, []).append('\n'.join(text.splitlines()[start - 1:node.end_lineno]))
    for name in names:
        assert len(found.get(name, [])) == 1, f'{name}: expected one definition in {Path(path).name}'
        exec(compile(found[name][0], f'<{Path(path).name}:{name}>', 'exec'), globals())


def run_split(split, analyse_fn, token_scores_fn, map_diagnostics_fn, label='RFEM'):
    # Full-split run: tqdm, checkpoints every CHUNK_SIZE rows, resume, failure log, thermal watchdog.
    frame, sdir = SPLIT_FRAMES[split], split_dir(split)
    done = completed_ids(split)
    todo = frame[~frame.sentence_id.isin(done)]
    audit = audit_ids_for(split, frame)
    buffers = {k: [] for k in ['metrics_all_orders', 'per_sentence', 'diagnostics', 'map_diagnostics', 'token_scores',
                               'timing', 'curves', 'perturbations', 'failures']}
    status = dict(split=split, expected=len(frame), already_done=len(done), stopped_reason=None)
    print(f'{split}: {len(frame)} sentences, {len(done)} already done, {len(todo)} to run')
    started = time.perf_counter()
    bar = tqdm(todo.itertuples(index=False), total=len(todo), desc=f'{label}: {split}', unit='sentence', dynamic_ncols=True)
    try:
        for i, row in enumerate(bar):
            if watchdog.tripped():
                status['stopped_reason'] = f'thermal watchdog: {watchdog.reason}'
                break
            t_row = time.perf_counter()
            gold = int(row.label) if int(row.label) >= 0 else None
            try:
                r = analyse_fn(row.sentence_id, row.sentence, gold)
                res = evaluate_sentence(r)
                metrics = res['metrics'].assign(split=split)
                buffers['metrics_all_orders'].append(metrics)
                if len(metrics):
                    buffers['per_sentence'].append(collapse_metrics(metrics).assign(split=split, n_tokens=len(r['tokens'])))
                buffers['diagnostics'].append(res['diagnostics'].assign(split=split))
                buffers['map_diagnostics'].append(pd.DataFrame(map_diagnostics_fn(r)).assign(split=split))
                buffers['token_scores'].append(token_scores_fn(r).assign(sentence_id=row.sentence_id))
                if row.sentence_id in audit and len(res['curves']):
                    buffers['curves'].append(res['curves'])
                    buffers['perturbations'].append(res['perturbations'])
                buffers['timing'].append(pd.DataFrame([dict(res['timing'], split=split, row_wall_s=time.perf_counter() - t_row,
                                                            prediction=r['prediction'], gold_label=gold)]))
                del r, res
            except Exception as exc:
                buffers['failures'].append(pd.DataFrame([dict(sentence_id=row.sentence_id, error=f'{type(exc).__name__}: {exc}'[:500])]))
                buffers['timing'].append(pd.DataFrame([dict(sentence_id=row.sentence_id, split=split, failed=True)]))
            if (i + 1) % CHUNK_SIZE == 0:
                write_chunk(split, buffers)
            if (i + 1) % 10 == 0:
                bar.set_postfix_str(watchdog.status_text())
    except KeyboardInterrupt:
        status['stopped_reason'] = 'interrupted by user'
    finally:
        bar.close()
        write_chunk(split, buffers)
        status.update(completed=len(completed_ids(split)), wall_seconds_this_session=time.perf_counter() - started,
                      peak_temperatures_c=dict(watchdog.peak), finished_utc=datetime.now(timezone.utc).isoformat())
        status['complete'] = status['completed'] == len(frame) and status['stopped_reason'] is None
        json_save(sdir / 'STATUS.json', status)
    if status['stopped_reason']:
        raise ThermalStop(f"{split} stopped ({status['stopped_reason']}); finished sentences are saved. "
                          f"Let the laptop cool, set RESUME_RUN_ID = {RUN_ID!r} and Run All.")
    return status


def summarise_split(split, methods):
    # Mean of each metric over evaluable sentences, 95% sentence-bootstrap interval, map status, runtime.
    per = load_split(split, 'per_sentence')
    for col in ['evaluable', 'arbitrary_order', 'single_word']:
        per[col] = to_bool(per[col])
    timing = load_split(split, 'timing')
    timing = timing[~to_bool(timing['failed'])] if 'failed' in timing else timing
    rows = []
    for method in methods:
        f = per[per.method == method]
        ev = f[f.evaluable]
        row = dict(method=method, label=METHOD_LABELS.get(method, method), evaluable=len(ev),
                   empty_or_constant=int(f.arbitrary_order.sum()))
        for i, metric in enumerate(METRICS):
            lo, hi = bootstrap_ci_batched(ev[metric], seed_offset=i)
            row.update({metric: float(ev[metric].mean()), f'{metric}_ci_low': lo, f'{metric}_ci_high': hi})
        runtime_col = f'runtime_{method}_s'
        row['runtime_median_s'] = float(timing[runtime_col].median()) if runtime_col in timing else float('nan')
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / split / 'metric_summary.csv', index=False)
    gold = pd.to_numeric(timing.gold_label, errors='coerce')
    accuracy = float((timing.prediction == gold)[gold.notna()].mean()) if gold.notna().any() else float('nan')
    return dict(per=per, summary=summary, timing=timing, accuracy=accuracy)


def results_table(summary):
    # Readable table: mean [95% interval] per metric.
    t = pd.DataFrame({'Method': summary.label, 'Sentences used': summary.evaluable, 'Empty/constant maps': summary.empty_or_constant})
    for metric, name in [('dauc', 'Deletion AUC (lower better)'), ('iauc', 'Insertion AUC (higher better)'),
                         ('delta_af', 'Delta A^F (higher better)')]:
        t[name] = [f'{m:.3f}  [{lo:.3f}, {hi:.3f}]' for m, lo, hi in
                   zip(summary[metric], summary[f'{metric}_ci_low'], summary[f'{metric}_ci_high'])]
    t['Runtime, median s/sentence'] = [f'{v:.4f}' if v == v else '-' for v in summary.runtime_median_s]
    return t.set_index('Method')


def plot_metric_bars(summary, title, path):
    # One panel per metric; bars with values; random words as a dotted line (as in the earlier reports).
    explain = summary[summary.method != 'random_control']
    rnd = summary[summary.method == 'random_control']
    with plt.rc_context(DEFAULT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.4), facecolor='white')
        for ax, metric in zip(axes, METRICS):
            x = np.arange(len(explain))
            values = explain[metric].to_numpy()
            lows, highs = explain[f'{metric}_ci_low'].to_numpy(), explain[f'{metric}_ci_high'].to_numpy()
            err = np.clip(np.vstack([values - lows, highs - values]), 0, None)
            ax.bar(x, values, color=[METHOD_COLORS.get(m, '#888888') for m in explain.method], width=0.62,
                   yerr=err, capsize=4, error_kw=dict(ecolor='#333333', linewidth=1.1))
            span = max(np.nanmax(np.abs(highs)), np.nanmax(np.abs(lows)), 1e-6)
            for xi, v, lo, hi in zip(x, values, lows, highs):
                if v >= 0:
                    ax.text(xi, max(hi, v) + 0.02 * span, f'{v:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
                else:
                    ax.text(xi, min(lo, v) - 0.02 * span, f'{v:.3f}', ha='center', va='top', fontsize=11, fontweight='bold')
            top, bottom = max(np.nanmax(highs), 0), min(np.nanmin(lows), 0)
            panel_title = METRIC_TITLES[metric]
            if len(rnd):
                rv = float(rnd[metric].iloc[0])
                ax.axhline(rv, color=METHOD_COLORS['random_control'], linestyle=':', linewidth=2.2)
                panel_title += f'\nrandom words = {rv:.3f}'
                top, bottom = max(top, rv), min(bottom, rv)
            ax.set_ylim(bottom - 0.12 * span if bottom < 0 else 0, top + 0.16 * span)
            ax.axhline(0, color='#333333', linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in explain.method], rotation=25, ha='right', fontsize=11)
            ax.set_title(panel_title, fontsize=13)
            ax.tick_params(axis='y', labelsize=11)
            ax.grid(axis='y', alpha=0.3)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Area under the probability curve', fontsize=12)
        if len(rnd):
            fig.legend([matplotlib.lines.Line2D([], [], color=METHOD_COLORS['random_control'], linestyle=':', linewidth=2.2)],
                       ['Random words (control); error bars = 95% interval'], loc='lower center', fontsize=11, frameon=False)
        fig.suptitle(title, fontsize=15, fontweight='bold')
        fig.tight_layout(rect=[0, 0.05, 1, 0.93])
        fig.savefig(path, dpi=180, facecolor='white')
        fig.savefig(Path(path).with_suffix('.pdf'), facecolor='white')
        plt.show()


def mean_curves(split, methods, grid_points=11):
    # Average perturbation curves over evaluable sentences (tie draws / permutations averaged within a sentence).
    per = load_split(split, 'per_sentence')
    per['evaluable'] = to_bool(per['evaluable'])
    ok = set(zip(per.loc[per.evaluable, 'sentence_id'], per.loc[per.evaluable, 'method']))
    grid = np.linspace(0, 1, grid_points)
    acc = {}
    for f in sorted((OUT / split / 'chunks').glob('curves_*.parquet')):
        c = pd.read_parquet(f, columns=['sentence_id', 'method', 'order_id', 'direction', 'm', 'q', 'probability'])
        c = c[c.method.isin(methods)]
        for (sid, method), g in c.groupby(['sentence_id', 'method'], sort=False):
            if (sid, method) not in ok:
                continue
            orders = [o for o in g.order_id.unique() if o.startswith(('random_ties', 'permutation'))] or list(g.order_id.unique())
            g = g[g.order_id.isin(orders)]
            for direction, gd in g.groupby('direction'):
                ys = [np.interp(grid, o.sort_values('m').q, o.sort_values('m').probability) for _, o in gd.groupby('order_id')]
                acc.setdefault((method, direction), []).append(np.mean(ys, axis=0))
    return grid, {k: (np.mean(v, axis=0), len(v)) for k, v in acc.items()}


def plot_mean_curves(split, methods, title, path):
    grid, curves = mean_curves(split, methods)
    with plt.rc_context(DEFAULT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), facecolor='white')
        for ax, direction in zip(axes, DIRECTIONS):
            for method in methods:
                if (method, direction) not in curves:
                    continue
                y, n = curves[(method, direction)]
                style = dict(linestyle=':', linewidth=2.2) if method == 'random_control' else dict(marker='o', linewidth=2.4, markersize=5)
                ax.plot(grid, y, color=METHOD_COLORS.get(method, '#888888'), label=f'{METHOD_LABELS.get(method, method)} (n={n})', **style)
            ax.set_title(DIRECTION_TITLES[direction], fontsize=13)
            ax.set_xlabel('Fraction of words masked' if direction.startswith('deletion') else 'Fraction of words restored', fontsize=12)
            ax.set_ylim(0, 1.02)
            ax.tick_params(labelsize=11)
            ax.grid(alpha=0.3)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Probability of the predicted class', fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=min(len(labels), 4), fontsize=11, frameon=False)
        fig.suptitle(title, fontsize=15, fontweight='bold')
        fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.27, wspace=0.22)
        fig.savefig(path, dpi=180, facecolor='white')
        fig.savefig(Path(path).with_suffix('.pdf'), facecolor='white')
        plt.show()


def plot_sentence_curves(curves, sid, text, methods, path):
    # Perturbation curves of one sentence (position-tie order; random words = mean of the permutations).
    with plt.rc_context(DEFAULT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), facecolor='white')
        for ax, direction in zip(axes, DIRECTIONS):
            for method in methods:
                f = curves[(curves.method == method) & (curves.direction == direction)]
                if method == 'random_control':
                    f = f.groupby('q', as_index=False).probability.mean()
                    ax.plot(f.q, f.probability, color=METHOD_COLORS[method], linestyle=':', linewidth=2.2, label=METHOD_LABELS[method])
                else:
                    f = f[f.order_id.isin(['position_ties', 'fixed'])].sort_values('m')
                    ax.plot(f.q, f.probability, color=METHOD_COLORS.get(method, '#888888'), marker='o', linewidth=2.4,
                            markersize=6, label=METHOD_LABELS.get(method, method))
            ax.set_title(DIRECTION_TITLES[direction], fontsize=13)
            ax.set_xlabel('Fraction of words', fontsize=12)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Probability of the predicted class', fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=11, frameon=False)
        wrapped = textwrap.wrap(f'{sid}: "{text}"', 150)   # AG NEWS CHANGE: AG texts are longer; wrap instead of clipping
        fig.suptitle('\n'.join(wrapped), fontsize=14, fontweight='bold')
        fig.subplots_adjust(left=0.06, right=0.98, top=0.80 - 0.05 * (len(wrapped) - 1), bottom=0.25, wspace=0.22)   # AG NEWS CHANGE
        fig.savefig(path, dpi=180, facecolor='white')
        fig.savefig(Path(path).with_suffix('.pdf'), facecolor='white')
        plt.close(fig)


def plot_k_sensitivity(summary, path):
    # Our RFEM across K (lines), with rollout, raw attention and random words as horizontal references.
    ks = [k for k in K_VALUES if f'rfem_K{k}' in set(summary.method)]
    s = summary.set_index('method')
    with plt.rc_context(DEFAULT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), facecolor='white')
        for ax, metric in zip(axes, METRICS):
            vals = [s.loc[f'rfem_K{k}', metric] for k in ks]
            ax.plot(ks, vals, marker='o', linewidth=2.4, markersize=8, color=METHOD_COLORS['rfem_K0.0'], label='Our RFEM')
            for k, v in zip(ks, vals):
                ax.annotate(f'{v:.3f}', (k, v), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10)
            for ref, style in [('random_control', ':'), ('attention_rollout', '--'), ('raw_attention', '-.')]:
                if ref in s.index:
                    ax.axhline(s.loc[ref, metric], color=METHOD_COLORS[ref], linestyle=style, linewidth=2,
                               label=f'{METHOD_LABELS[ref]} ({s.loc[ref, metric]:.3f})')
            ax.set_title(METRIC_TITLES[metric], fontsize=13)
            ax.set_xlabel('K', fontsize=12)
            ax.set_xticks(ks)
            ax.tick_params(labelsize=11)
            ax.grid(axis='y', alpha=0.3)
            ax.spines[['top', 'right']].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=11, frameon=False)
        fig.suptitle(f'Our RFEM: sensitivity to K ({DATASET_LABEL})', fontsize=15, fontweight='bold')   # AG NEWS CHANGE
        fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.24, wspace=0.22)
        fig.savefig(path, dpi=180, facecolor='white')
        fig.savefig(Path(path).with_suffix('.pdf'), facecolor='white')
        plt.show()


def plot_runtime(summary, title, path):
    s = summary[summary.runtime_median_s.notna()]
    with plt.rc_context(DEFAULT_RC):
        fig, ax = plt.subplots(figsize=(10, 0.8 * len(s) + 2), facecolor='white')
        y = np.arange(len(s))
        ax.barh(y, s.runtime_median_s, color=[METHOD_COLORS.get(m, '#888888') for m in s.method], height=0.6)
        for yi, v in zip(y, s.runtime_median_s):
            ax.text(v, yi, f'  {v * 1000:.1f} ms', va='center', fontsize=11, fontweight='bold')
        ax.set_yticks(y, s.label, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel('Median seconds per sentence (explanation only)', fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_xlim(0, s.runtime_median_s.max() * 1.3)
        ax.grid(axis='x', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=180, facecolor='white')
        fig.savefig(Path(path).with_suffix('.pdf'), facecolor='white')
        plt.show()


# ---- AG NEWS CHANGE (added section): AG-News-specific setup, checks, frozen samples and runtime estimate ----
# Nothing below changes the explanation methods or the evaluation protocol above.
DATASET_LABEL = 'AG News test sample'

CLASS_COLORS = {'World': '#1f77b4', 'Sports': '#2ca02c', 'Business': '#d62728', 'Sci/Tech': '#9467bd'}   # tab10 colours

MODEL_FILES = ['config.json', 'pytorch_model.bin', 'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json',
               'README.md', 'train_args.json', 'log.txt']           # the Flax weights are not needed

MAIN_PER_CLASS, PILOT_PER_CLASS = 250, 12

DEMO_MAX_TOKENS, DEMO_TOKEN_STEP, DEMO_COUNT, DEMO_MIN_PER_CLASS = 32, 8, 10, 2

LABEL_CHECK_MIN_ACCURACY = 0.90

LABEL_CHECK_BATCH = 64


def git_blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def ensure_model_snapshot():
    # Download the pinned revision once (Hub revision checked first); afterwards the same call only resolves the cache.
    # Every file is verified against the Hub's own hashes at download time (LFS sha256 for the weights, git blob sha1
    # for small files); the verified hashes are stored in MODEL_MANIFEST and re-checked offline on every later run.
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.file_download import are_symlinks_supported
    from huggingface_hub import constants as hf_constants
    try:
        path = snapshot_download(MODEL_NAME, revision=MODEL_REVISION, allow_patterns=MODEL_FILES, local_files_only=True)
        downloaded = False
        if not all((Path(path) / f).is_file() for f in MODEL_FILES) or not MODEL_MANIFEST.is_file():
            raise FileNotFoundError(path)
    except Exception:
        if not ALLOW_MODEL_DOWNLOAD:
            raise RuntimeError(f'{MODEL_NAME}@{MODEL_REVISION} is not cached and ALLOW_MODEL_DOWNLOAD is False.')
        info = HfApi().model_info(MODEL_NAME, revision=MODEL_REVISION, files_metadata=True)
        if info.sha != MODEL_REVISION:
            raise RuntimeError(f'Hub resolved {info.sha}, not the pinned {MODEL_REVISION}.')
        # huggingface_hub marks a cache folder as symlink-capable *before* testing it, so its parallel download threads can
        # attempt symlinks during the test (WinError 1314 without the Windows symlink privilege). Running the test once,
        # single-threaded, first makes the library use its documented copy mode. It does not change any downloaded byte.
        symlinks = are_symlinks_supported(hf_constants.HF_HUB_CACHE)
        path = snapshot_download(MODEL_NAME, revision=MODEL_REVISION, allow_patterns=MODEL_FILES)
        hub = {s.rfilename: s for s in info.siblings}
        verified = {}
        for f in MODEL_FILES:
            s = hub[f]
            if s.lfs is not None:
                ok = sha256_file(Path(path) / f) == s.lfs.sha256
                verified[f] = dict(hub_lfs_sha256=s.lfs.sha256, matches=ok)
            else:
                ok = git_blob_sha1(Path(path) / f) == s.blob_id
                verified[f] = dict(hub_git_blob_sha1=s.blob_id, matches=ok)
            if not ok:
                raise RuntimeError(f'{f}: downloaded file does not match the Hub hash; stop and inspect {path}.')
        json_save(MODEL_MANIFEST, dict(repo=MODEL_NAME, revision=MODEL_REVISION, hub_resolved_sha=info.sha,
                                       downloaded_utc=datetime.now(timezone.utc).isoformat(), cache_path=str(path),
                                       cache_symlinks_supported=symlinks, verified_against_hub=verified,
                                       files={f: dict(sha256=sha256_file(Path(path) / f), bytes=(Path(path) / f).stat().st_size)
                                              for f in MODEL_FILES}))
        downloaded = True
    path = Path(path)
    assert path.name == MODEL_REVISION, f'cache folder {path} is not the pinned revision'
    files = {f: dict(sha256=sha256_file(path / f), bytes=(path / f).stat().st_size) for f in MODEL_FILES if (path / f).is_file()}
    missing = [f for f in MODEL_FILES if f not in files]
    assert not missing, f'missing model files {missing}'
    manifest = json.loads(MODEL_MANIFEST.read_text(encoding='utf-8'))
    changed = [f for f in MODEL_FILES if manifest['files'][f]['sha256'] != files[f]['sha256']]
    assert manifest['revision'] == MODEL_REVISION and not changed, f'model files differ from {MODEL_MANIFEST.name}: {changed}'
    return dict(repo=MODEL_NAME, revision=MODEL_REVISION, cache_path=str(path), downloaded_this_run=downloaded, files=files,
                verified_against_hub=manifest['verified_against_hub'],
                train_args=json.loads((path / 'train_args.json').read_text(encoding='utf-8')))


def check_model_config(mdl):
    cfg = mdl.config
    found = dict(num_hidden_layers=cfg.num_hidden_layers, num_attention_heads=cfg.num_attention_heads, num_labels=cfg.num_labels,
                 id2label={int(k): v for k, v in cfg.id2label.items()}, max_position_embeddings=cfg.max_position_embeddings)
    expected = dict(num_hidden_layers=12, num_attention_heads=12, num_labels=4,
                    id2label={k: f'LABEL_{k}' for k in range(4)}, max_position_embeddings=512)
    problems = [f'{k}: {found[k]} != expected {v}' for k, v in expected.items() if found[k] != v]
    if problems:
        raise RuntimeError(f'Model config differs from the expected one: {problems}')
    return found


def hardware_info():
    info = dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, python=sys.version.split()[0])
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout.strip().split(', ')
        info.update(driver=out[0], gpu_memory_total=out[1])
    except Exception:
        info.update(driver=None)
    return info


@torch.no_grad()
def predict_texts(texts, batch_size=LABEL_CHECK_BATCH):
    # Probabilities from the GPU scorer; padded batches of similar length (attention mask set), no truncation.
    enc = [tokenizer(t)['input_ids'] for t in texts]
    over = [i for i, ids in enumerate(enc) if len(ids) > model.config.max_position_embeddings]
    if over:
        raise ValueError(f'{len(over)} texts exceed {model.config.max_position_embeddings} tokens: {over[:10]}')
    order = np.argsort([len(e) for e in enc], kind='stable')
    probs = np.zeros((len(texts), model.config.num_labels))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        width = max(len(enc[i]) for i in idx)
        ids = torch.zeros((len(idx), width), dtype=torch.long)
        att = torch.zeros_like(ids)
        for row, i in enumerate(idx):
            ids[row, :len(enc[i])] = torch.tensor(enc[i])
            att[row, :len(enc[i])] = 1
        logits_ = scorer(input_ids=ids.to(SCORE_DEVICE), attention_mask=att.to(SCORE_DEVICE),
                         token_type_ids=torch.zeros_like(ids).to(SCORE_DEVICE), output_attentions=False).logits
        probs[idx] = logits_.float().softmax(-1).double().cpu().numpy()
    return probs, np.array([len(e) for e in enc])


def label_order_check(test_frame, out_dir):
    # Predict the whole test split; accuracy and the 4 x 4 confusion matrix (rows = gold, columns = prediction).
    # The labels are never remapped. Stops (raises) if the diagonal does not dominate or accuracy < 0.90.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    probs, lengths = predict_texts(test_frame.sentence.tolist())
    pred = probs.argmax(1)
    gold = test_frame.label.to_numpy()
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (gold, pred), 1)
    accuracy = float((pred == gold).mean())
    row_dominant = [bool(cm[i, i] > np.delete(cm[i], i).max()) for i in range(4)]
    col_dominant = [bool(cm[i, i] > np.delete(cm[:, i], i).max()) for i in range(4)]
    passed = all(row_dominant) and all(col_dominant) and accuracy >= LABEL_CHECK_MIN_ACCURACY
    pred_frame = pd.DataFrame(dict(sentence_id=test_frame.sentence_id, row_id=test_frame.row_id, gold_label=gold,
                                   predicted_class=pred, correct=pred == gold, wordpiece_tokens=lengths,
                                   **{f'p_class{k}': probs[:, k] for k in range(4)}))
    result = dict(split='test', rows=len(gold), accuracy=accuracy, correct=int((pred == gold).sum()),
                  confusion_matrix_rows_gold_cols_pred=cm.tolist(),
                  confusion_row_percent=(100 * cm / cm.sum(1, keepdims=True)).round(2).tolist(),
                  class_names=CLASS_NAMES, diagonal_dominates_rows=row_dominant, diagonal_dominates_columns=col_dominant,
                  min_accuracy=LABEL_CHECK_MIN_ACCURACY, passed=passed, labels_remapped=False,
                  device=f'{SCORE_DEVICE} (padded batches of {LABEL_CHECK_BATCH}, attention mask, no truncation)',
                  seconds=time.perf_counter() - t0, model=f'{MODEL_NAME}@{MODEL_REVISION}', dataset=f'{DATASET_REPO}@{DATASET_REVISION}')
    saved = out_dir / 'test_predictions.csv'
    if saved.is_file():
        old = pd.read_csv(saved)
        same_pred = bool((old.predicted_class.to_numpy() == pred).all())
        max_gap = float(np.abs(old[[f'p_class{k}' for k in range(4)]].to_numpy() - probs).max())
        result['reproduced_previous'] = dict(same_predictions=same_pred, max_probability_difference=max_gap)
        assert same_pred and max_gap < PROB_TOLERANCE, f'label-order check not reproduced: {result["reproduced_previous"]}'
    else:
        pred_frame.to_csv(saved, index=False, float_format='%.10g')
    json_save(out_dir / 'label_order_check.json', result)
    if not passed:
        raise RuntimeError(f'LABEL-ORDER CHECK FAILED (accuracy {accuracy:.4f}, row/column dominance '
                           f'{row_dominant}/{col_dominant}). Stop and report; labels are not remapped.')
    return result, pred_frame


def length_report(lengths, name):
    x = np.asarray(lengths)
    return dict(set=name, rows=len(x), min=int(x.min()), median=float(np.median(x)), mean=float(x.mean()),
                p90=float(np.quantile(x, 0.9)), p99=float(np.quantile(x, 0.99)), max=int(x.max()),
                over_128=int((x > 128).sum()), over_512=int((x > 512).sum()))


def _write_or_reproduce(frame, path):
    path = Path(path)
    cols = ['sentence_id', 'row_id', 'label', 'class_name', 'wordpiece_tokens', 'text']
    if path.is_file():
        previous = pd.read_csv(path, keep_default_na=False)
        pd.testing.assert_frame_equal(previous[cols].reset_index(drop=True), frame[cols].reset_index(drop=True), check_dtype=False)
        return 'reproduced exactly'
    frame.to_csv(path, index=False)
    return 'written'


def freeze_samples(test, train):
    # test/train: internal frames (ag_frame) with a wordpiece_tokens column. Seed 42 throughout; each set uses a fresh
    # numpy Generator(PCG64) seeded with SEED; classes are drawn in label order from the sorted row-ID pool of that
    # class, without replacement (the SST-2 pilot rule). The text is taken from the pinned parquet file unchanged.
    rng = np.random.default_rng(SEED)
    main_ids = []
    for label in range(4):
        pool = np.sort(test.loc[test.label == label, 'row_id'].to_numpy())
        main_ids += sorted(int(i) for i in rng.choice(pool, size=MAIN_PER_CLASS, replace=False))
    main = test.set_index('row_id').loc[main_ids].reset_index()
    rng = np.random.default_rng(SEED)
    pilot_ids = []
    for label in range(4):
        pool = np.sort(train.loc[train.label == label, 'row_id'].to_numpy())
        pilot_ids += sorted(int(i) for i in rng.choice(pool, size=PILOT_PER_CLASS, replace=False))
    pilot = train.set_index('row_id').loc[pilot_ids].reset_index()
    # Demonstrations: test rows outside the main sample with <= limit WordPieces (incl. [CLS]/[SEP]).
    limit = DEMO_MAX_TOKENS
    rest = test[~test.row_id.isin(main_ids)]
    while True:
        cand = rest[rest.wordpiece_tokens <= limit]
        counts = cand.label.value_counts().reindex(range(4), fill_value=0)
        if (counts >= DEMO_MIN_PER_CLASS).all():
            break
        limit += DEMO_TOKEN_STEP
    rng = np.random.default_rng(SEED)
    demo_ids = []
    for label in range(4):
        pool = np.sort(cand.loc[cand.label == label, 'row_id'].to_numpy())
        demo_ids += sorted(int(i) for i in rng.choice(pool, size=DEMO_MIN_PER_CLASS, replace=False))
    pool = np.sort(cand.loc[~cand.row_id.isin(demo_ids), 'row_id'].to_numpy())
    demo_ids += sorted(int(i) for i in rng.choice(pool, size=DEMO_COUNT - len(demo_ids), replace=False))
    demos = test.set_index('row_id').loc[demo_ids].reset_index()
    demos.insert(0, 'demo_id', [f'D{i + 1}' for i in range(len(demos))])
    sets = {'main': main, 'pilot': pilot, 'demos': demos}
    for f in sets.values():
        f['class_name'] = f.label.map(CLASS_NAMES)
        f.rename(columns={'sentence': 'text'}, inplace=True)
    worked = demos.sort_values(['wordpiece_tokens', 'row_id']).iloc[0]
    assert len(main) == 1000 and main.label.value_counts().to_dict() == {k: MAIN_PER_CLASS for k in range(4)}
    assert len(pilot) == 48 and pilot.label.value_counts().to_dict() == {k: PILOT_PER_CLASS for k in range(4)}
    assert len(demos) == DEMO_COUNT and (demos.label.value_counts().reindex(range(4), fill_value=0) >= DEMO_MIN_PER_CLASS).all()
    assert not set(demos.row_id) & set(main.row_id)
    files = {'main': AG_DIR / 'main_test1000_seed42.csv', 'pilot': AG_DIR / 'pilot_train48_seed42.csv',
             'demos': AG_DIR / 'demonstrations_D1_D10_seed42.csv'}
    out = {}
    for k, f in sets.items():
        status = _write_or_reproduce(f, files[k])
        out[k] = dict(file=files[k].name, sha256=sha256_file(files[k]), rows=len(f), status=status)
    out['rules'] = dict(
        seed=SEED, generator='numpy.random.default_rng(SEED), fresh for each set; classes in label order 0..3; '
                             'rng.choice without replacement from the sorted row-ID pool; IDs sorted within each class',
        main=f'test split, {MAIN_PER_CLASS} per class',
        pilot=f'train split, {PILOT_PER_CLASS} per class',
        demos=(f'test rows not in the main sample with <= {limit} WordPieces (incl. [CLS]/[SEP]); '
               f'{DEMO_MIN_PER_CLASS} per class (D1-D8, class order), then {DEMO_COUNT - 4 * DEMO_MIN_PER_CLASS} more from the remaining '
               'candidates of any class (D9-D10, row-ID order)'),
        demo_token_limit_used=int(limit), demo_token_limit_raised=bool(limit != DEMO_MAX_TOKENS),
        demo_candidates_per_class={int(k): int(v) for k, v in counts.items()},
        worked_example='shortest of D1-D10 by WordPiece count, ties -> lowest row ID')
    out['worked_example'] = dict(demo_id=worked.demo_id, sentence_id=worked.sentence_id, row_id=int(worked.row_id),
                                 wordpiece_tokens=int(worked.wordpiece_tokens))
    return out, main, pilot, demos


def ag_frame(frame, split):
    # Internal frame: the unchanged `text` column is carried in the `sentence` column used by run_split().
    f = frame.reset_index(drop=True)
    return pd.DataFrame(dict(sentence_id=[f'ag_{split}_{i:06d}' for i in range(len(f))], row_id=np.arange(len(f)),
                             label=f['label'].astype(int).to_numpy(), sentence=f['text'].to_numpy()))


def runtime_estimate(timing, targets, n_boot=BOOTSTRAP_DRAWS):
    # Per-text wall time is modelled as a power law in x = WordPiece tokens x words (unique inputs grow with words,
    # cost per input with tokens), fitted on the measured pilot rows (log-log least squares). Totals are predicted for
    # each target set from its own length distribution; the 95% interval resamples the pilot rows (fit uncertainty)
    # and adds the residual spread of each predicted row (multiplicative log-normal noise).
    t = timing[['n_tokens', 'n_groups', 'row_wall_s']].dropna()
    t = t[t.n_groups > 0]
    lx = np.log((t.n_tokens * t.n_groups).to_numpy(float))
    ly = np.log(t.row_wall_s.to_numpy(float))
    b, a = np.polyfit(lx, ly, 1)
    resid_sd = float(np.std(ly - (a + b * lx), ddof=2))
    rng = np.random.default_rng([SEED, 11])
    out = dict(model='log(row_wall_s) = a + b log(n_tokens * n_words)', a=float(a), b=float(b), residual_sd_log=resid_sd,
               pilot_rows=len(t), pilot_mean_s=float(t.row_wall_s.mean()), pilot_median_s=float(t.row_wall_s.median()))
    for name, (n_tok, n_grp) in targets.items():
        x = np.log(np.maximum(np.asarray(n_tok, float) * np.asarray(n_grp, float), 1))
        point = float(np.exp(a + b * x + resid_sd ** 2 / 2).sum())
        totals = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(t), len(t))
            bb, aa = np.polyfit(lx[idx], ly[idx], 1)
            sd = np.std(ly[idx] - (aa + bb * lx[idx]), ddof=2)
            totals.append(float(np.exp(aa + bb * x + rng.normal(0, sd, len(x))).sum()))
        lo, hi = np.quantile(totals, [0.025, 0.975])
        out[name] = dict(rows=len(x), median_tokens=float(np.median(n_tok)), median_words=float(np.median(n_grp)),
                         total_minutes=point / 60, ci95_minutes=[float(lo) / 60, float(hi) / 60])
    return out
