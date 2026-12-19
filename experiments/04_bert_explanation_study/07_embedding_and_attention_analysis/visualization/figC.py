"""Figures FINAL_C_function_word_share, FINAL_C_S9_D1_weight_vs_norm, FINAL_C_alpha_vs_fnorm + C_ numbers.

    <rfem python> 03_bert_embedding\\figC.py            (no GPU work)
Every plotted number is re-derived from the per-text / per-token tables and asserted before plotting.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

METHODS = ['rfem_K0.0', 'meghna_rfem', 'attention_rollout', 'raw_attention', 'norm_weighted']
MLABEL = {'rfem_K0.0': 'Our RFEM (K = 0)', 'meghna_rfem': "Meghna's RFEM", 'attention_rollout': 'Standard rollout',
          'raw_attention': 'Raw attention', 'norm_weighted': 'Norm-weighted attention'}
GCOL = {'CLS': '#6250d6', 'SEP': '#eda100', 'punctuation': '#008300', 'function': '#e87ba4', 'content': '#1baf7a'}
GMK = {'CLS': 's', 'SEP': '^', 'punctuation': 'v', 'function': 'o', 'content': 'D'}
numbers = {}
MCOL = dict(METHOD_COLORS)          # private copy: the exec'd shared code redefines METHOD_COLORS
plt.rcParams.update(STYLE_RC)

# load and re-derive
SUMM, PT = {}, {}
for ds in ['sst2', 'agnews']:
    out = out_dir(ds)
    st = json.loads((out / 'C_STATUS.json').read_text(encoding='utf-8'))
    assert st['state'] == 'complete' and st['decomposition_check']['max_abs_err'] < 1e-4
    assert st['raw_attention_check']['max_abs_err'] < 1e-5
    numbers[f'C_{ds}_decomposition_check_max_abs_err'] = st['decomposition_check']['max_abs_err']
    numbers[f'C_{ds}_raw_attention_recompute_max_abs_err'] = st['raw_attention_check']['max_abs_err']
    pt, sm = pd.read_csv(out / 'C_per_text.csv'), pd.read_csv(out / 'C_summary.csv')
    for m in METHODS:
        p, r = pt[pt.method == m], sm[sm.method == m].iloc[0]
        assert len(p) == r.n_texts and abs(p.fw_share_top3.mean() - r.fw_share) < 1e-12
        assert abs(p.spearman_logfreq.dropna().mean() - r.rho) < 1e-12 and abs(p.chance_share.mean() - r.chance) < 1e-12
        numbers[f'C_{ds}_{m}_fw_share_top3'] = dict(mean=round(r.fw_share, 4), lo=round(r.fw_lo, 4), hi=round(r.fw_hi, 4),
                                                    n_texts=int(r.n_texts))
        numbers[f'C_{ds}_{m}_spearman_logfreq'] = dict(mean=round(r.rho, 4), lo=round(r.rho_lo, 4), hi=round(r.rho_hi, 4),
                                                       n_texts=int(r.n_texts_rho))
    r0 = sm[sm.method == METHODS[0]].iloc[0]
    numbers[f'C_{ds}_chance_fw_share'] = dict(mean=round(r0.chance, 4), lo=round(r0.chance_lo, 4), hi=round(r0.chance_hi, 4))
    for _, r in sm[sm.method.str.startswith('norm_weighted_minus_')].iterrows():
        numbers[f'C_{ds}_{r.method}_fw_share'] = dict(mean=round(r.fw_share, 4), lo=round(r.fw_lo, 4), hi=round(r.fw_hi, 4))
    SUMM[ds], PT[ds] = sm, pt

# ---- 1. function-word share ----
rows = []
for ds in ['sst2', 'agnews']:
    for m in METHODS:
        r = SUMM[ds][SUMM[ds].method == m].iloc[0]
        rows.append(dict(dataset=ds, method=m, fw_share=r.fw_share, lo=r.fw_lo, hi=r.fw_hi, chance=r.chance,
                         n_texts=int(r.n_texts)))
plotted = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(TEXTW, 2.8))
w, gap = 0.15, 0.03
for c, ds in enumerate(['sst2', 'agnews']):
    for k, m in enumerate(METHODS):
        r = plotted[(plotted.dataset == ds) & (plotted.method == m)].iloc[0]
        x = c + (k - 2) * (w + gap)
        ax.bar(x, r.fw_share, width=w, color=MCOL[m], label=MLABEL[m] if c == 0 else None, zorder=2)
        ax.errorbar(x, r.fw_share, yerr=[[r.fw_share - r.lo], [r.hi - r.fw_share]], color='#333333', lw=0.9,
                    capsize=2, zorder=3)
        ax.text(x, r.hi + 0.02, f'{r.fw_share:.2f}', ha='center', va='bottom', fontsize=7, color=INK, zorder=6,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.9))
    ch = plotted[plotted.dataset == ds].chance.iloc[0]
    ax.hlines(ch, c - 2.6 * (w + gap), c + 2.6 * (w + gap), colors=MCOL['random_control'], linestyles=':',
              lw=1.6, zorder=4, label='Chance (random word order)' if c == 0 else None)
    ax.text(c - 2.65 * (w + gap), ch, f'{ch:.2f}', va='center', ha='right', fontsize=7, color=MUTED)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"SST-2 ({DATASETS['sst2']['n_texts']} texts)", f"AG News ({DATASETS['agnews']['n_texts']:,} texts)"])
ax.set_xlim(-0.66, 1.52)
ax.set_ylim(0, 1)
ax.set_ylabel('Share of the top-3 words\nthat are function words')
ax.grid(axis='y', color='#E3E3E3', lw=0.6, zorder=0)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.28), fontsize=7.5)
fig.tight_layout()
save_figure(fig, 'FINAL_C_function_word_share', plotted)
plt.close(fig)

# ---- 2. S9 and D1: raw attention vs norm-weighted, per word ----
exec(compile(DATASETS['sst2']['shared'].read_text(encoding='utf-8'), 'shared', 'exec'), globals())
source_tree = ast.parse(DATASETS['sst2']['source'].read_text(encoding='utf-8-sig'))
SPECIAL_TOKENS = source_assignment('SPECIAL_TOKENS')
rows = []
for ds, did in [('sst2', 'S9'), ('agnews', 'D1')]:
    d = pd.read_parquet(out_dir(ds) / 'C_demo_token_scores.parquet')
    d = d[d.demo_id == did].sort_values('position')
    assert len(d) > 0
    groups = word_groups(d.token.tolist())
    raw, nw = group_scores(d.raw_attention.to_numpy(), groups), group_scores(d.norm_weighted.to_numpy(), groups)
    for i, g in enumerate(groups):
        rows.append(dict(dataset=ds, demo_id=did, word_index=i, word=g['word'], function_word=g['word'].lower() in STOPWORDS,
                         raw_attention=raw[i], norm_weighted=nw[i], raw_attention_rel=raw[i] / raw.max(),
                         norm_weighted_rel=nw[i] / nw.max(), text=d.text.iloc[0]))
plotted = pd.DataFrame(rows)
nwords = [len(plotted[plotted.demo_id == k]) for k in ['S9', 'D1']]
fig, axes = plt.subplots(2, 1, figsize=(TEXTW, 4.6), gridspec_kw=dict(height_ratios=[1, 1]))
for ax, did in zip(axes, ['S9', 'D1']):
    p = plotted[plotted.demo_id == did]
    x = np.arange(len(p))
    for xi, fw in zip(x, p.function_word):
        if fw:
            ax.axvspan(xi - 0.5, xi + 0.5, color='#ECECEC', zorder=0, lw=0)
    bw = 0.38
    ax.bar(x - bw / 2, p.raw_attention_rel, width=bw, color=MCOL['raw_attention'], label=MLABEL['raw_attention'], zorder=2)
    ax.bar(x + bw / 2, p.norm_weighted_rel, width=bw, color=MCOL['norm_weighted'], label=MLABEL['norm_weighted'], zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(p.word, rotation=55, ha='right', fontsize=7)
    for t, fw in zip(ax.get_xticklabels(), p.function_word):
        t.set_color('#9A9A9A' if fw else INK)
    ax.set_xlim(-0.6, len(p) - 0.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Word score /\nits own maximum')
    ds = p.dataset.iloc[0]
    ax.set_title(f"{did} ({DATASETS[ds]['label']} demonstration text)", color=INK, loc='left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E3E3E3', lw=0.6, zorder=0)
from matplotlib.patches import Patch
h, l = axes[0].get_legend_handles_labels()
h.append(Patch(facecolor='#ECECEC', edgecolor='none')); l.append('Function word (grey label and band)')
fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.96))
save_figure(fig, 'FINAL_C_S9_D1_weight_vs_norm', plotted.drop(columns='text'))
plt.close(fig)
for did in ['S9', 'D1']:
    p = plotted[plotted.demo_id == did]
    numbers[f'C_{did}_top3_raw_attention'] = ' | '.join(p.sort_values('raw_attention', ascending=False, kind='stable').word.head(3))
    numbers[f'C_{did}_top3_norm_weighted'] = ' | '.join(p.sort_values('norm_weighted', ascending=False, kind='stable').word.head(3))

# ---- 3. alpha vs ||f(x)|| at layer 12 ----
rows, fig = [], None
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 3.0), sharey=True)
for c, ds in enumerate(['sst2', 'agnews']):
    tok = pd.read_parquet(out_dir(ds) / 'C_token_scores.parquet')
    assert tok.sentence_id.nunique() == DATASETS[ds]['n_texts']
    rho = float(scipy.stats.spearmanr(tok.alpha_cls_mean, tok.fnorm_mean_heads).statistic)
    numbers[f'C_{ds}_spearman_alpha_vs_fnorm_tokens'] = round(rho, 4)
    ax = axes[c]
    for g in ['content', 'function', 'punctuation', 'SEP', 'CLS']:
        t = tok[tok.group == g]
        ax.scatter(t.alpha_cls_mean, t.fnorm_mean_heads, s=2 if g in ('content', 'function', 'punctuation') else 5,
                   color=GCOL[g], alpha=0.25, lw=0, rasterized=True, zorder=2)
        mx, my = t.alpha_cls_mean.median(), t.fnorm_mean_heads.median()
        ax.scatter(mx, my, s=46, marker=GMK[g], color=GCOL[g], edgecolor='white', lw=0.9, zorder=5,
                   label=GROUP_LABELS[g] if c == 0 else None)
        rows.append(dict(dataset=ds, group=g, n_tokens=len(t), median_alpha_cls=mx, median_fnorm=my,
                         mean_alpha_cls=t.alpha_cls_mean.mean(), mean_fnorm=t.fnorm_mean_heads.mean()))
        numbers[f'C_{ds}_{g}_median_alpha_cls_L12'] = round(float(mx), 5)
        numbers[f'C_{ds}_{g}_median_fnorm_L12'] = round(float(my), 4)
    ax.set_xscale('log')
    ax.set_title(f"{DATASETS[ds]['label']} ({len(tok):,} tokens)", color=INK)
    ax.text(0.03, 0.97, f'Spearman $\\rho$ = {rho:.2f}', transform=ax.transAxes, va='top', fontsize=7.5, color=MUTED)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color='#EFEFEF', lw=0.5, zorder=0)
axes[0].set_ylabel(r'Mean value-vector norm $\overline{\|f_h(x_j)\|}$')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=7.5,
           title='large marker = group median, dots = tokens (layer 12)', title_fontsize=7)
fig.supxlabel(r'Mean attention weight from [CLS] over the 12 heads, $\bar\alpha(\mathrm{CLS}, j)$ (log scale)',
              fontsize=8.5, color=INK, y=0.02)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
save_figure(fig, 'FINAL_C_alpha_vs_fnorm', pd.DataFrame(rows))
plt.close(fig)

update_numbers(numbers)
print(f'saved 3 C figures; {len(numbers)} C_ numbers written')
print(pd.DataFrame(rows).round(4).to_string(index=False))
print({k: v for k, v in numbers.items() if k.startswith(('C_S9', 'C_D1')) or 'alpha_vs' in k})
