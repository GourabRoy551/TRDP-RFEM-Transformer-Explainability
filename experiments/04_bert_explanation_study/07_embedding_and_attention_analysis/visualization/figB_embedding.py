"""Figures FINAL_B_embedding_parts and FINAL_B_input_composition + B_ numbers (no GPU work).

    <rfem python> 03_bert_embedding\\figB_embedding.py

FINAL_B_embedding_parts   : box plot of ||t|| per token group (tokens pooled; whiskers 1.5 IQR, outliers not
                            drawn); ||s|| (one vector) and ||p|| (median over positions >= 1; position 0 = [CLS]
                            marked separately) as reference lines.
FINAL_B_input_composition : dot plot of cos(x, t), cos(x, p), cos(x, s) per token group, mean over texts with
                            95 % bootstrap interval (unit = text), from B_summary.csv.
All plotted numbers are re-derived from the per-token table and asserted before plotting.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()
from matplotlib import cbook

C_T, C_P, C_S = '#2a78d6', '#eb6834', '#1baf7a'                       # validated (dataviz): token, position, segment
BOX_GROUPS = ['CLS', 'SEP', 'punctuation', 'function', 'content']
TICK = {'CLS': '[CLS]', 'SEP': '[SEP]', 'punctuation': 'Punct-\nuation', 'function': 'Function\nwords',
        'content': 'Content\nwords'}
DOT_GROUPS = ['content', 'function', 'punctuation', 'SEP', 'CLS']   # bottom -> top in the dot plot
COS = [('cos_x_t', 'token  cos(x, t)', C_T, 'o'), ('cos_x_p', 'position  cos(x, p)', C_P, 's'),
       ('cos_x_s', 'segment  cos(x, s)', C_S, 'D')]

box_rows, dot_rows, ref, numbers, data, summ = [], [], {}, {}, {}, {}
for ds in ['sst2', 'agnews']:
    out = out_dir(ds)
    tok = pd.read_parquet(out / 'B_per_token.parquet')
    sm = pd.read_csv(out / 'B_summary.csv')
    st = json.loads((out / 'B_STATUS.json').read_text(encoding='utf-8'))
    assert st['state'] == 'complete' and st['ln_check_max_abs_err'] < 1e-5
    per_text = tok.groupby(['sentence_id', 'group'])[sm.measure.unique().tolist()].mean().reset_index()
    for _, r in sm.iterrows():
        val = (tok.groupby('sentence_id')[r.measure].mean() if r.group == 'all'
               else per_text.loc[per_text.group == r.group, r.measure]).mean()
        assert abs(val - r['mean']) < 1e-12, (ds, r.group, r.measure)
        numbers[f'B_{ds}_{r.group}_{r.measure}'] = dict(mean=round(float(r['mean']), 4), lo=round(float(r.lo), 4),
                                                        hi=round(float(r.hi), 4), n_texts=int(r.n_texts))
    numbers[f'B_{ds}_ln_check_max_abs_err'] = st['ln_check_max_abs_err']
    numbers[f'B_{ds}_n_tokens'] = int(len(tok))
    data[ds], summ[ds] = tok, sm

    # reference values for the box plot
    s_val = tok.s_norm.iloc[0]
    assert np.ptp(tok.s_norm) < 1e-9
    p_rest = tok.loc[tok.pos >= 1, 'p_norm']
    p0 = tok.loc[tok.pos == 0, 'p_norm']
    assert np.ptp(p0) < 1e-9 and (tok.loc[tok.pos == 0, 'group'] == 'CLS').all()
    ref[ds] = dict(s_norm=float(s_val), p_norm_median_pos_ge1=float(p_rest.median()),
                   p_norm_q1_pos_ge1=float(p_rest.quantile(0.25)), p_norm_q3_pos_ge1=float(p_rest.quantile(0.75)),
                   p_norm_pos0=float(p0.iloc[0]))
    numbers[f'B_{ds}_s_norm'] = round(ref[ds]['s_norm'], 4)
    numbers[f'B_{ds}_p_norm_median_pos_ge1'] = round(ref[ds]['p_norm_median_pos_ge1'], 4)
    numbers[f'B_{ds}_p_norm_pos0'] = round(ref[ds]['p_norm_pos0'], 4)
    for g in BOX_GROUPS:
        v = tok.loc[tok.group == g, 't_norm'].to_numpy()
        bs = cbook.boxplot_stats(v, whis=1.5)[0]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        assert np.allclose([bs['q1'], bs['med'], bs['q3']], [q1, med, q3])
        box_rows.append(dict(dataset=ds, group=g, part='t_norm', n_tokens=len(v), whislo=bs['whislo'], q1=q1,
                             median=med, q3=q3, whishi=bs['whishi'], mean=v.mean(), **ref[ds]))
    for g in DOT_GROUPS:
        for m, *_ in COS:
            r = sm[(sm.group == g) & (sm.measure == m)].iloc[0]
            dot_rows.append(dict(dataset=ds, group=g, measure=m, mean=r['mean'], lo=r.lo, hi=r.hi,
                                 n_texts=int(r.n_texts), n_tokens=int(r.n_tokens)))
box_rows, dot_rows = pd.DataFrame(box_rows), pd.DataFrame(dot_rows)


def rf_t_cls(tok):
    v = tok.loc[tok.group == 'CLS', 't_norm']
    assert np.ptp(v) < 1e-9
    return float(v.iloc[0])
plt.rcParams.update(STYLE_RC)

# ---- C: ||t|| box plot with ||p|| and ||s|| as reference lines ----
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.7), sharey=True)
for c, ds in enumerate(['sst2', 'agnews']):
    ax, tok, rf = axes[c], data[ds], ref[ds]
    vals = [tok.loc[tok.group == g, 't_norm'].to_numpy() for g in BOX_GROUPS]
    x = np.arange(len(BOX_GROUPS))
    bp = ax.boxplot(vals, positions=x, widths=0.5, whis=1.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(color='#555555', lw=0.8),
                    capprops=dict(color='#555555', lw=0.8), boxprops=dict(edgecolor='#555555', lw=0.6))
    for b in bp['boxes']:
        b.set_facecolor(C_T); b.set_alpha(0.85)
    for x0, v in zip(x, vals):                       # [CLS] and [SEP] are one word each: draw the single value
        if np.ptp(v) < 1e-9:
            ax.hlines(v[0], x0 - 0.25, x0 + 0.25, color=C_T, lw=3.2, zorder=4)
    ax.axhline(rf['s_norm'], color=C_S, ls='--', lw=1.3, zorder=1)
    ax.axhline(rf['p_norm_median_pos_ge1'], color=C_P, ls='--', lw=1.3, zorder=1)
    ax.plot(0, rf['p_norm_pos0'], marker='s', ms=5, color=C_P, ls='none', zorder=5)
    ax.annotate(f"$\\|t\\|$ = {rf_t_cls(tok):.2f}, position 0: $\\|p_0\\|$ = {rf['p_norm_pos0']:.2f}",
                (0, rf['p_norm_pos0']), xytext=(18, -3), textcoords='offset points', fontsize=7, color=MUTED, va='center')
    ax.text(0.55, rf['s_norm'] + 0.1, f"segment $\\|s\\|$ = {rf['s_norm']:.2f}", ha='left', va='bottom',
            fontsize=7.5, color=MUTED)
    ax.text(-0.5, rf['p_norm_median_pos_ge1'] - 0.05,
            f"position $\\|p_i\\|$, median over $i \\geq 1$ = {rf['p_norm_median_pos_ge1']:.2f}", ha='left', va='top',
            fontsize=7.5, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([TICK[g] for g in BOX_GROUPS], fontsize=7.5)
    ax.set_xlim(-0.6, len(BOX_GROUPS) - 0.4)
    ax.set_title(f"{DATASETS[ds]['label']} ({len(tok):,} tokens)", color=INK)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, 2.25)
axes[0].set_ylabel(r'Word-embedding norm $\|t_i\|$')
fig.tight_layout()
save_figure(fig, 'FINAL_B_embedding_parts', box_rows)
plt.close(fig)

# ---- A: composition dot plot ----
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.6), sharey=True)
off = {'cos_x_t': 0.2, 'cos_x_p': 0.0, 'cos_x_s': -0.2}
for c, ds in enumerate(['sst2', 'agnews']):
    ax = axes[c]
    for yi, g in enumerate(DOT_GROUPS):
        if yi % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color='#F4F4F2', zorder=0, lw=0)
        for m, lab, col, mk in COS:
            r = dot_rows[(dot_rows.dataset == ds) & (dot_rows.group == g) & (dot_rows.measure == m)].iloc[0]
            ax.errorbar(r['mean'], yi + off[m], xerr=[[r['mean'] - r.lo], [r.hi - r['mean']]], fmt=mk, color=col,
                        ms=5, mec='white', mew=0.6, elinewidth=1.0, capsize=0, zorder=3,
                        label=lab if (c == 0 and yi == 0) else None)
    ax.set_yticks(range(len(DOT_GROUPS)))
    ax.set_yticklabels([GROUP_LABELS[g] for g in DOT_GROUPS])
    ax.set_ylim(-0.5, len(DOT_GROUPS) - 0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_title(DATASETS[ds]['label'], color=INK)
    ax.grid(axis='x', color='#E3E3E3', lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker=mk, color=col, ls='none', ms=5.5, mec='white', mew=0.6) for _, _, col, mk in COS]
fig.legend(handles, [lab for _, lab, _, _ in COS], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.supxlabel(r'Cosine between the input sum $x = t + p + s$ and each part (mean over texts, 95 % CI)',
              fontsize=8.5, color=INK, y=0.02)
fig.tight_layout(rect=(0, 0.03, 1, 0.93))
save_figure(fig, 'FINAL_B_input_composition', dot_rows)
plt.close(fig)

update_numbers(numbers)
print(f'saved FINAL_B_embedding_parts and FINAL_B_input_composition (pdf/png/csv); {len(numbers)} B_ numbers written')
print(pd.DataFrame(ref).round(3).to_string())
