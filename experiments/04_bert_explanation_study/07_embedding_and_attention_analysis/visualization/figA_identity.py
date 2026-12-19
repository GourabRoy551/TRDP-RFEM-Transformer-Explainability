"""Figure FINAL_A_identity_by_layer + A_ numbers (no GPU work).

    <rfem python> 03_bert_embedding\\figA_identity.py
Every plotted number is re-derived from the per-text table and asserted equal to A_summary.csv before plotting.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

SST2_SHARED = DATASETS['sst2']['shared']     # only for the unchanged bootstrap_ci_batched + constants
exec(compile(SST2_SHARED.read_text(encoding='utf-8'), str(SST2_SHARED), 'exec'), globals())
assert BOOTSTRAP_DRAWS == 2000 and SEED == 42

PLOT_GROUPS = ['CLS', 'SEP', 'function', 'content']
GCOL = {'CLS': '#6250d6', 'SEP': '#eda100', 'function': '#e87ba4', 'content': '#1baf7a'}   # validated (dataviz)
GSTY = {'CLS': dict(marker='s', ls='-'), 'SEP': dict(marker='^', ls='-'),
        'function': dict(marker='o', ls='--'), 'content': dict(marker='D', ls='-')}
GROUP_ORDER = GROUPS + ['all']

plotted, numbers = [], {}
for ds in ['sst2', 'agnews']:
    out = out_dir(ds)
    pt = pd.read_parquet(out / 'A_per_text.parquet')
    sm = pd.read_csv(out / 'A_summary.csv')
    assert pt.sentence_id.nunique() == DATASETS[ds]['n_texts']
    for _, r in sm.iterrows():
        sub = pt[(pt.group == r.group) & (pt.layer == r.layer)]
        assert len(sub) == r.n_texts
        assert abs(sub.mean_cos.mean() - r.mean_cos) < 1e-12 and abs(sub.ident_share.mean() - r.ident_share) < 1e-12
    for g, l in [('content', 12), ('function', 12), ('CLS', 12)]:          # spot-check the intervals
        gi = GROUP_ORDER.index(g)
        sub = pt[(pt.group == g) & (pt.layer == l)]
        r = sm[(sm.group == g) & (sm.layer == l)].iloc[0]
        assert np.allclose(bootstrap_ci_batched(sub.mean_cos, seed_offset=10_000 + 100 * gi + l), (r.cos_lo, r.cos_hi))
        assert np.allclose(bootstrap_ci_batched(sub.ident_share, seed_offset=20_000 + 100 * gi + l), (r.ident_lo, r.ident_hi))
    for _, r in sm.iterrows():
        for meas, (m, lo, hi) in {'cos': ('mean_cos', 'cos_lo', 'cos_hi'),
                                  'ident': ('ident_share', 'ident_lo', 'ident_hi')}.items():
            plotted.append(dict(dataset=ds, group=r.group, layer=int(r.layer), measure=meas, mean=r[m], lo=r[lo],
                                hi=r[hi], n_texts=int(r.n_texts), n_tokens=int(r.n_tokens)))
            if int(r.layer) in (1, 6, 12):
                numbers[f'A_{ds}_{r.group}_{meas}_L{int(r.layer)}'] = dict(
                    mean=round(float(r[m]), 4), lo=round(float(r[lo]), 4), hi=round(float(r[hi]), 4), n_texts=int(r.n_texts))
    for g in GROUP_ORDER:
        s = sm[sm.group == g].sort_values('layer')
        below = s[s.ident_share < 0.5]
        numbers[f'A_{ds}_{g}_first_layer_ident_below_half'] = int(below.layer.iloc[0]) if len(below) else None
plotted = pd.DataFrame(plotted)

# ---- figure ----
plt.rcParams.update(STYLE_RC)
fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 4.7), sharex=True)
for c, ds in enumerate(['sst2', 'agnews']):
    for r, (meas, ylab) in enumerate([('cos', r'cos$(h_i^{(\ell)},\,h_i^{(0)})$'),
                                      ('ident', 'Share of tokens closest\nto their own $h_i^{(0)}$')]):
        ax = axes[r, c]
        for g in PLOT_GROUPS:
            d = plotted[(plotted.dataset == ds) & (plotted.group == g) & (plotted.measure == meas)].sort_values('layer')
            ax.fill_between(d.layer, d.lo, d.hi, color=GCOL[g], alpha=0.22, linewidth=0)
            ax.plot(d.layer, d['mean'], color=GCOL[g], lw=1.6, ms=3.6, label=GROUP_LABELS[g], **GSTY[g])
        ax.set_ylim(-0.02, 1.03)
        ax.set_xticks(range(0, 13, 2))
        ax.grid(axis='y', color='#E3E3E3', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        if r == 0:
            n = DATASETS[ds]['n_texts']
            ax.set_title(f"{DATASETS[ds]['label']} ({n:,} texts)", color=INK)
        if r == 1:
            ax.set_xlabel(r'Layer $\ell$ (0 = embedding output)')
            ax.axhline(0.5, color='#999999', lw=0.7, ls=':')
        if c == 0:
            ax.set_ylabel(ylab)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.035))
fig.tight_layout(rect=(0, 0, 1, 0.97))
save_figure(fig, 'FINAL_A_identity_by_layer', plotted)
plt.close(fig)
update_numbers(numbers)
print(f'saved FINAL_A_identity_by_layer (pdf/png/csv); {len(numbers)} A_ numbers written')
