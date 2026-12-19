"""Step 9: combined evaluation of all methods on both datasets (CPU only; no method is rerun).

    <rfem python> 04_kernel_shap\\kshap_combined.py

Per-text values (unchanged per_sentence chunks of collapse_metrics):
  existing methods: the same saved runs Session 1 used (03_bert_embedding/anaD_paired.py SOURCES), asserted to
                    reproduce their saved metric_summary.csv exactly;
  norm-weighted   : 03_bert_embedding/outputs/<ds>/D_full;   Kernel SHAP: 04_kernel_shap/outputs/<ds>.
Means use evaluable texts only (as summarise_split); paired differences use texts evaluable for both methods.
Paired: n, mean difference [95 % bootstrap CI], Wilcoxon signed-rank p (two-sided), share of texts where the first
method is better (higher Delta A^F), share tied. No subset was used (pilot decision: all 1,000 AG News texts).
Runtime (same GPU, RTX 4060 Laptop): GPU forward pass (median of 50 texts, kshap_runtime_gpu.py) + the method's saved
readout median. Meghna's RFEM: its saved runtime, already timed with its own GPU forward pass. Kernel SHAP: GPU
forward + median kernel_shap_s (all coalitions scored on the GPU). The originally saved runtimes are listed as well.
Outputs: ALL_main_table_{sst2,agnews}.csv, ALL_paired_{sst2,agnews}.csv, ALL_per_topic_agnews.csv,
ALL_runtime.csv, ALL_ / SHAP_ keys in final_numbers.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *
ENV = gpu_guard.assert_rfem_env(require_cuda=False)

exec(compile(DATASETS['sst2']['shared'].read_text(encoding='utf-8'), 'shared', 'exec'), globals())   # bootstrap, METRICS
assert BOOTSTRAP_DRAWS == 2000 and SEED == 42 and METRICS == ('dauc', 'iauc', 'delta_af')
S2 = AGN / '04_kernel_shap'
MLABEL = {'rfem_K0.0': 'Our RFEM (K = 0)', 'meghna_rfem': "Meghna's RFEM", 'attention_rollout': 'Standard rollout',
          'raw_attention': 'Raw attention', 'norm_weighted': 'Norm-weighted attention', 'kernel_shap': 'Kernel SHAP',
          'random_control': 'Random words'}
ORDER = ['kernel_shap', 'norm_weighted', 'raw_attention', 'meghna_rfem', 'attention_rollout', 'rfem_K0.0', 'random_control']
SST2_CMP = SST2_ROOT / 'comparison' / 'outputs' / 'comparison_20261019T130547_262107Z' / 'validation'
SOURCES = {'sst2': {'raw_attention': SST2_CMP, 'meghna_rfem': SST2_CMP, 'random_control': SST2_CMP,
                    'rfem_K0.0': SAVED_RUNS['sst2']['ours'], 'attention_rollout': SAVED_RUNS['sst2']['ours']},
           'agnews': {'raw_attention': SAVED_RUNS['agnews']['ours'], 'random_control': SAVED_RUNS['agnews']['ours'],
                      'rfem_K0.0': SAVED_RUNS['agnews']['ours'], 'attention_rollout': SAVED_RUNS['agnews']['ours'],
                      'meghna_rfem': SAVED_RUNS['agnews']['meghna']}}
SPLIT = {'sst2': 'validation', 'agnews': 'main'}
NEW = {'norm_weighted': lambda ds: S1_DIR / 'outputs' / ds / 'D_full' / SPLIT[ds],
       'kernel_shap': lambda ds: S2 / 'outputs' / ds / SPLIT[ds]}
PAIRS = [('kernel_shap', 'raw_attention'), ('kernel_shap', 'meghna_rfem'), ('kernel_shap', 'norm_weighted'),
         ('kernel_shap', 'random_control'), ('meghna_rfem', 'raw_attention')]
TOPICS = {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}


def chunks(folder, kind):
    return pd.concat([pd.read_parquet(f) for f in sorted((folder / 'chunks').glob(f'{kind}_*.parquet'))], ignore_index=True)


def per_sentence(folder):
    p = chunks(folder, 'per_sentence')
    for c in ['evaluable', 'arbitrary_order', 'single_word']:
        p[c] = to_bool(p[c])
    return p


def ci(x, off):
    return bootstrap_ci_batched(np.asarray(x, float), seed_offset=off)


numbers, all_main, all_pairs, topic_rows, rt_rows = {}, [], [], [], []
for ds in ['sst2', 'agnews']:
    tables = {}
    for m, folder in SOURCES[ds].items():                 # existing methods: saved per-text values, not rerun
        p = per_sentence(folder)
        tables[m] = p[p.method == m]
        saved = pd.read_csv(folder / 'metric_summary.csv').set_index('method').loc[m]
        ev = tables[m][tables[m].evaluable]
        assert len(ev) == saved.evaluable, (ds, m)
        for i, metric in enumerate(METRICS):
            lo, hi = ci(ev[metric], i)
            assert abs(ev[metric].mean() - saved[metric]) < 1e-12 and np.allclose([lo, hi], [saved[f'{metric}_ci_low'], saved[f'{metric}_ci_high']])
    for m, fn in NEW.items():                              # new methods: complete runs, summary must re-derive exactly
        folder = fn(ds)
        st = json.loads((folder / 'STATUS.json').read_text(encoding='utf-8'))
        assert st['complete'] and st['completed'] == DATASETS[ds]['n_texts'], (ds, m, st)
        assert not list((folder / 'chunks').glob('failures_*.parquet')), (ds, m, 'failures present')
        p = per_sentence(folder)
        tables[m] = p[p.method == m]
        assert tables[m].sentence_id.nunique() == len(tables[m]) == DATASETS[ds]['n_texts']
        ms = pd.read_csv(folder / 'metric_summary.csv').set_index('method').loc[m]
        ev = tables[m][tables[m].evaluable]
        for i, metric in enumerate(METRICS):
            lo, hi = ci(ev[metric], i)
            assert abs(ev[metric].mean() - ms[metric]) < 1e-12 and np.allclose([lo, hi], [ms[f'{metric}_ci_low'], ms[f'{metric}_ci_high']])
        # the random control evaluated next to each new method must equal the saved one, text by text
        r_new = p[p.method == 'random_control'].set_index('sentence_id').delta_af
        r_old = tables['random_control'].set_index('sentence_id').delta_af
        err = float((r_new - r_old.loc[r_new.index]).abs().max())
        assert err < 1e-4, (ds, m, err)
        numbers[f'ALL_{ds}_random_control_{m}_run_vs_saved_max_abs_diff'] = err
    ids = {m: set(t.sentence_id) for m, t in tables.items()}
    assert all(v == ids['kernel_shap'] for v in ids.values()), 'methods cover different texts'

    # ---- main table ----
    rows = []
    for m in ORDER:
        t = tables[m]
        ev = t[t.evaluable]
        row = dict(dataset=ds, method=m, label=MLABEL[m], n_texts=len(t), used=len(ev), excluded=len(t) - len(ev),
                   excluded_empty_or_constant=int(t.arbitrary_order.sum()), excluded_single_word=int((t.single_word & ~t.arbitrary_order).sum()))
        for i, metric in enumerate(METRICS):
            lo, hi = ci(ev[metric], i)
            row.update({metric: float(ev[metric].mean()), f'{metric}_ci_low': lo, f'{metric}_ci_high': hi})
            numbers[f'ALL_{ds}_{m}_{metric}'] = dict(mean=round(float(ev[metric].mean()), 4), lo=round(lo, 4), hi=round(hi, 4), n=len(ev))
        rows.append(row)
    main = pd.DataFrame(rows)
    main.to_csv(S2 / f'ALL_main_table_{ds}.csv', index=False)
    all_main.append(main)

    # ---- paired Delta A^F ----
    prow = []
    for k, (a, b) in enumerate(PAIRS):
        ta, tb = tables[a].set_index('sentence_id'), tables[b].set_index('sentence_id')
        both = ta.index[ta.evaluable].intersection(tb.index[tb.evaluable])
        d = (ta.loc[both, 'delta_af'] - tb.loc[both, 'delta_af']).to_numpy()
        lo, hi = ci(d, 60 + k)
        p = float(scipy.stats.wilcoxon(d).pvalue) if np.any(d != 0) else float('nan')
        prow.append(dict(dataset=ds, comparison=f'{a} - {b}', first=a, second=b, n=len(d), mean_diff=float(d.mean()),
                         ci_low=lo, ci_high=hi, wilcoxon_p=p, share_first_better=float((d > 0).mean()),
                         share_tied=float((d == 0).mean()), same_texts_as_full_sample=True))
        numbers[f'ALL_{ds}_paired_{a}_minus_{b}_delta_af'] = dict(
            n=len(d), mean=round(float(d.mean()), 4), lo=round(lo, 4), hi=round(hi, 4), wilcoxon_p=float(f'{p:.3g}'),
            share_first_better=round(float((d > 0).mean()), 4))
    paired = pd.DataFrame(prow)
    paired.to_csv(S2 / f'ALL_paired_{ds}.csv', index=False)
    all_pairs.append(paired)

    # ---- per topic (AG News; topic = the text's dataset label) ----
    if ds == 'agnews':
        for m in ORDER:
            t = tables[m][tables[m].evaluable]
            for lab, name in TOPICS.items():
                x = t[pd.to_numeric(t.gold_label) == lab].delta_af
                lo, hi = ci(x, 100 + lab)
                topic_rows.append(dict(method=m, label=MLABEL[m], topic=name, n=len(x), delta_af=float(x.mean()), ci_low=lo, ci_high=hi))
                numbers[f'ALL_agnews_topic_{name}_{m}_delta_af'] = dict(mean=round(float(x.mean()), 4), lo=round(lo, 4), hi=round(hi, 4), n=len(x))
        assert all(r['n'] > 0 for r in topic_rows)

    # ---- runtime on the same GPU ----
    gpu_fwd = float(pd.read_csv(S2 / 'outputs' / 'runtime_gpu' / f'{ds}_gpu_forward_50.csv').gpu_forward_s.median())
    t_ours = chunks(SAVED_RUNS[ds]['ours'], 'timing')
    t_meg = chunks(SAVED_RUNS[ds]['meghna'], 'timing')
    t_nw = chunks(NEW['norm_weighted'](ds), 'timing')
    t_ks = chunks(NEW['kernel_shap'](ds), 'timing')
    readout = {'raw_attention': t_ours.raw_attention_readout_s.median(), 'attention_rollout': t_ours.standard_rollout_s.median(),
               'rfem_K0.0': (t_ours.rfem_per_head_rollout_s + t_ours['rfem_filter_aggregate_readout_K0.0_s']).median(),
               'norm_weighted': t_nw.norm_weighted_readout_s.median(), 'kernel_shap': t_ks.kernel_shap_s.median()}
    saved_rt = {'raw_attention': t_ours.runtime_raw_attention_s.median(), 'attention_rollout': t_ours.runtime_attention_rollout_s.median(),
                'rfem_K0.0': t_ours['runtime_rfem_K0.0_s'].median(), 'norm_weighted': t_nw.runtime_norm_weighted_s.median(),
                'kernel_shap': t_ks.runtime_kernel_shap_s.median(), 'meghna_rfem': t_meg.runtime_meghna_rfem_s.median()}
    for m in ORDER[:-1]:
        gpu_s = float(t_meg.meghna_generate_rfem_s.median()) if m == 'meghna_rfem' else gpu_fwd + float(readout[m])
        how = ('saved: own GPU forward + readout' if m == 'meghna_rfem' else
               'GPU forward (50-text median) + saved median readout' if m != 'kernel_shap' else
               'GPU forward (50-text median) + median Kernel SHAP time (GPU coalition scoring)')
        rt_rows.append(dict(dataset=ds, method=m, label=MLABEL[m], median_s_per_text_gpu=gpu_s, how=how,
                            saved_runtime_median_s=float(saved_rt[m]), gpu_forward_median_s=gpu_fwd))
        numbers[f'ALL_{ds}_{m}_runtime_median_s_gpu'] = round(gpu_s, 5)

    # ---- Kernel SHAP run facts ----
    md = chunks(NEW['kernel_shap'](ds), 'map_diagnostics')
    md = md[md.method == 'kernel_shap']
    numbers.update({f'SHAP_{ds}_n_exact': int(to_bool(md.exact).sum()), f'SHAP_{ds}_M_median': float(md.M.median()),
                    f'SHAP_{ds}_additivity_max': float(md.additivity_error.max()),
                    f'SHAP_{ds}_share_texts_with_negative_phi': round(float(md.phi.fillna('').map(
                        lambda s: min(map(float, s.split())) < 0 if s else False).mean()), 4),
                    f'SHAP_{ds}_distinct_coalitions_median': float(md.n_unique.median())})

main_both, pairs_both = pd.concat(all_main), pd.concat(all_pairs)
topics, runtime = pd.DataFrame(topic_rows), pd.DataFrame(rt_rows)
topics.to_csv(S2 / 'ALL_per_topic_agnews.csv', index=False)
runtime.to_csv(S2 / 'ALL_runtime.csv', index=False)
update_numbers(numbers)

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
for ds in ['sst2', 'agnews']:
    print(f'\n=== {ds}: main table')
    print(main_both[main_both.dataset == ds][['label', 'used', 'excluded', 'dauc', 'dauc_ci_low', 'dauc_ci_high', 'iauc',
                                              'iauc_ci_low', 'iauc_ci_high', 'delta_af', 'delta_af_ci_low', 'delta_af_ci_high']].round(3).to_string(index=False))
    print(f'=== {ds}: paired Delta A^F')
    print(pairs_both[pairs_both.dataset == ds][['comparison', 'n', 'mean_diff', 'ci_low', 'ci_high', 'wilcoxon_p',
                                                'share_first_better', 'share_tied']].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
print('\n=== AG News per topic (Delta A^F)')
print(topics.pivot(index='label', columns='topic', values='delta_af').loc[[MLABEL[m] for m in ORDER]].round(3).to_string())
print('\n=== runtime (median s per text)')
print(runtime.pivot(index='label', columns='dataset', values='median_s_per_text_gpu').loc[[MLABEL[m] for m in ORDER[:-1]]].round(4).to_string())
print(runtime[['dataset', 'label', 'saved_runtime_median_s']].round(4).to_string(index=False))
print(f'\n{len(numbers)} ALL_/SHAP_ numbers written')
