"""Experiment D analysis (no GPU work): summary table, paired Delta A^F differences, figure FINAL_D_delta_af.

    <rfem python> 03_bert_embedding\\anaD_paired.py

Norm-weighted per-text values: D_full (unchanged run_split / evaluate_sentence / collapse_metrics).
Partner methods: per-text values from the saved report runs (not rerun):
  SST-2  : comparison run (raw attention, Meghna's RFEM, random) + our run (our RFEM K = 0, standard rollout)
  AG News: our run (raw attention, random, our RFEM K = 0, standard rollout) + Meghna's run (Meghna's RFEM)
Means use evaluable texts only (as summarise_split); paired differences use texts evaluable for both methods.
Paired: n, mean difference [95 % bootstrap CI], Wilcoxon signed-rank p (two-sided), share of texts where the first
method is better (higher Delta A^F). Saved partner means/CIs are recomputed with the unchanged bootstrap and asserted.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

exec(compile(DATASETS['sst2']['shared'].read_text(encoding='utf-8'), 'shared', 'exec'), globals())   # bootstrap, METRICS
assert BOOTSTRAP_DRAWS == 2000 and SEED == 42 and METRICS == ('dauc', 'iauc', 'delta_af')
MCOL = {'rfem_K0.0': '#4472C4', 'meghna_rfem': '#2E8B57', 'attention_rollout': '#C98A00', 'raw_attention': '#A03C96',
        'random_control': '#8C8C8C', 'norm_weighted': '#D2691E'}
MLABEL = {'rfem_K0.0': 'Our RFEM (K = 0)', 'meghna_rfem': "Meghna's RFEM", 'attention_rollout': 'Standard rollout',
          'raw_attention': 'Raw attention', 'norm_weighted': 'Norm-weighted attention', 'random_control': 'Random words'}
ORDER = ['norm_weighted', 'raw_attention', 'meghna_rfem', 'attention_rollout', 'rfem_K0.0']
SST2_CMP = SST2_ROOT / 'comparison' / 'outputs' / 'comparison_20261019T130547_262107Z' / 'validation'
SOURCES = {'sst2': {'raw_attention': SST2_CMP, 'meghna_rfem': SST2_CMP, 'random_control': SST2_CMP,
                    'rfem_K0.0': SAVED_RUNS['sst2']['ours'], 'attention_rollout': SAVED_RUNS['sst2']['ours']},
           'agnews': {'raw_attention': SAVED_RUNS['agnews']['ours'], 'random_control': SAVED_RUNS['agnews']['ours'],
                      'rfem_K0.0': SAVED_RUNS['agnews']['ours'], 'attention_rollout': SAVED_RUNS['agnews']['ours'],
                      'meghna_rfem': SAVED_RUNS['agnews']['meghna']}}
D_SPLIT = {'sst2': 'validation', 'agnews': 'main'}
BASE = AGN.parent                                    # common parent of both projects (for the 'source' column only)


def per_sentence(folder):
    p = pd.concat([pd.read_parquet(f) for f in sorted((folder / 'chunks').glob('per_sentence_*.parquet'))], ignore_index=True)
    for c in ['evaluable', 'arbitrary_order', 'single_word']:
        p[c] = to_bool(p[c])
    return p


summ_rows, pair_rows, numbers = [], [], {}
for ds in ['sst2', 'agnews']:
    dfolder = out_dir(ds) / 'D_full' / D_SPLIT[ds]
    st = json.loads((dfolder / 'STATUS.json').read_text(encoding='utf-8'))
    assert st['complete'] and st['completed'] == DATASETS[ds]['n_texts'], st
    assert not list((dfolder / 'chunks').glob('failures_*.parquet')), 'failures present'
    mine = per_sentence(dfolder)
    tables = {'norm_weighted': mine[mine.method == 'norm_weighted']}
    for m, folder in SOURCES[ds].items():
        p = per_sentence(folder)
        tables[m] = p[p.method == m]
        saved = pd.read_csv(folder / 'metric_summary.csv').set_index('method').loc[m]
        ev = tables[m][tables[m].evaluable]
        assert len(ev) == saved.evaluable, (ds, m)
        for i, metric in enumerate(METRICS):            # re-derive the saved summary exactly
            lo, hi = bootstrap_ci_batched(ev[metric], seed_offset=i)
            assert abs(ev[metric].mean() - saved[metric]) < 1e-12 and np.allclose([lo, hi], [saved[f'{metric}_ci_low'], saved[f'{metric}_ci_high']])
    # our random control (same seeds) must match the saved one
    r_mine = mine[mine.method == 'random_control'].set_index('sentence_id').delta_af
    r_saved = tables['random_control'].set_index('sentence_id').delta_af
    rc_err = float((r_mine - r_saved.loc[r_mine.index]).abs().max())
    assert rc_err < 1e-4, rc_err
    numbers[f'D_{ds}_random_control_mine_vs_saved_max_abs_diff'] = rc_err
    assert tables['norm_weighted'].sentence_id.nunique() == DATASETS[ds]['n_texts']

    for m in ORDER + ['random_control']:
        ev = tables[m][tables[m].evaluable]
        row = dict(dataset=ds, method=m, n_texts=len(tables[m]), evaluable=len(ev),
                   empty_or_constant=int(tables[m].arbitrary_order.sum()), source='D_full' if m == 'norm_weighted' else str(SOURCES[ds][m].relative_to(BASE)))
        for i, metric in enumerate(METRICS):
            lo, hi = bootstrap_ci_batched(ev[metric], seed_offset=i)
            row.update({metric: ev[metric].mean(), f'{metric}_lo': lo, f'{metric}_hi': hi})
            numbers[f'D_{ds}_{m}_{metric}'] = dict(mean=round(float(ev[metric].mean()), 4), lo=round(lo, 4), hi=round(hi, 4), n=len(ev))
        summ_rows.append(row)
    # summarise_split (unchanged) wrote its own summary for the norm-weighted run; it must agree exactly
    ms = pd.read_csv(dfolder / 'metric_summary.csv').set_index('method')
    for m in ['norm_weighted', 'random_control']:
        r = [x for x in summ_rows if x['dataset'] == ds and x['method'] == m][0]
        if m == 'norm_weighted':
            for metric in METRICS:
                assert abs(ms.loc[m, metric] - r[metric]) < 1e-12 and abs(ms.loc[m, f'{metric}_ci_low'] - r[f'{metric}_lo']) < 1e-12

    nw = tables['norm_weighted'].set_index('sentence_id')
    for k, other in enumerate(['raw_attention', 'meghna_rfem', 'random_control']):
        o = tables[other].set_index('sentence_id')
        both = nw.index[nw.evaluable].intersection(o.index[o.evaluable])
        d = (nw.loc[both, 'delta_af'] - o.loc[both, 'delta_af']).to_numpy()
        lo, hi = bootstrap_ci_batched(d, seed_offset=50 + k)
        p = float(scipy.stats.wilcoxon(d).pvalue) if np.any(d != 0) else float('nan')
        pair_rows.append(dict(dataset=ds, comparison=f'norm_weighted - {other}', n=len(d), mean_diff=d.mean(), lo=lo,
                              hi=hi, wilcoxon_p=p, share_first_better=float((d > 0).mean()),
                              share_tied=float((d == 0).mean())))
        numbers[f'D_{ds}_paired_norm_weighted_minus_{other}_delta_af'] = dict(
            n=len(d), mean=round(float(d.mean()), 4), lo=round(lo, 4), hi=round(hi, 4), wilcoxon_p=float(f'{p:.3g}'),
            share_nw_better=round(float((d > 0).mean()), 4))
    per_text = pd.concat([t.assign(source_method=m) for m, t in tables.items()], ignore_index=True)
    per_text.to_csv(out_dir(ds) / 'D_per_text_all_methods.csv', index=False)

summary, paired = pd.DataFrame(summ_rows), pd.DataFrame(pair_rows)
for ds in ['sst2', 'agnews']:
    summary[summary.dataset == ds].to_csv(out_dir(ds) / 'D_summary.csv', index=False)
    paired[paired.dataset == ds].to_csv(out_dir(ds) / 'D_paired.csv', index=False)
summary.to_csv(S1_DIR / 'outputs' / 'D_summary_both.csv', index=False)
paired.to_csv(S1_DIR / 'outputs' / 'D_paired_both.csv', index=False)

# ---- figure: Delta A^F by method, both datasets (style of report_figures AG_SST2_delta_af) ----
plt.rcParams.update(STYLE_RC)
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.6), sharey=True)
plotted = []
for c, ds in enumerate(['sst2', 'agnews']):
    ax, s = axes[c], summary[summary.dataset == ds].set_index('method')
    span = 0.5
    for yi, m in enumerate(ORDER[::-1]):
        v, lo, hi = s.loc[m, 'delta_af'], s.loc[m, 'delta_af_lo'], s.loc[m, 'delta_af_hi']
        ax.barh(yi, v, color=MCOL[m], height=0.62, xerr=[[v - lo], [hi - v]], capsize=2.5,
                error_kw=dict(ecolor='#333333', linewidth=0.9))
        ax.text(max(hi, 0) + 0.012, yi, f'{v:+.3f}', va='center', ha='left', fontsize=7.5, color=INK,
                fontweight='bold' if m == 'norm_weighted' else 'normal')
        plotted.append(dict(dataset=ds, method=m, delta_af=v, lo=lo, hi=hi, evaluable=int(s.loc[m, 'evaluable'])))
    rv = s.loc['random_control', 'delta_af']
    plotted.append(dict(dataset=ds, method='random_control', delta_af=rv, lo=s.loc['random_control', 'delta_af_lo'],
                        hi=s.loc['random_control', 'delta_af_hi'], evaluable=int(s.loc['random_control', 'evaluable'])))
    ax.axvline(rv, color=MCOL['random_control'], ls=':', lw=1.6)
    ax.text(rv + 0.008, -0.75, f'random words ({rv:+.3f})', ha='left', va='center', fontsize=7, color=MUTED)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_xlim(-0.08, 0.40)
    ax.set_ylim(-1.05, len(ORDER) - 0.45)
    ax.set_title(f"{DATASETS[ds]['label']} ({DATASETS[ds]['n_texts']:,} texts)", color=INK)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', color='#E3E3E3', lw=0.6)
axes[0].set_yticks(range(len(ORDER)))
axes[0].set_yticklabels([MLABEL[m] for m in ORDER[::-1]])
fig.supxlabel(r'$\Delta A^F$ (higher is better): mean over texts and 95 % bootstrap CI', fontsize=9, color=INK)
fig.tight_layout()
save_figure(fig, 'FINAL_D_delta_af', pd.DataFrame(plotted))
plt.close(fig)
update_numbers(numbers)

pd.set_option('display.width', 220)
print(summary[['dataset', 'method', 'evaluable', 'dauc', 'iauc', 'delta_af', 'delta_af_lo', 'delta_af_hi']].round(4).to_string(index=False))
print(paired.round(4).to_string(index=False))
print(f'{len(numbers)} D_ numbers written; figure FINAL_D_delta_af saved')
