"""Step 10: final figures of Session 2 (CPU only; GPU not used).

    <rfem python> 04_kernel_shap\\kshap_figures.py

FINAL_main_delta_af_all_methods, FINAL_main_three_metrics, FINAL_paired_shap, FINAL_runtime_vs_faithfulness
    <- ALL_main_table_*.csv, ALL_paired_*.csv, ALL_runtime.csv (Step 9); every plotted number asserted against those
       tables and against final_numbers.json.
FINAL_worked_S9_all_methods, FINAL_worked_D1_all_methods (word scores, each row / its own maximum)
    S9: report run arrays (ours_20261019T113925: S9_matrices.npz -> our RFEM F_K0.0 [CLS] row and raw attention,
        S9_M2_rollout_cls_bar.csv -> standard rollout; meghna_20261019T120943: S9_MEGHNA_step4_cls_full_bar.csv);
        asserted to reproduce the report's Table 5 values (as presentation/academic_report_examples did).
    D1: report run demos/D1_diagnostics.csv (raw, rollout, our RFEM; Meghna's from her run).
    Both: norm-weighted from 03_bert_embedding C_demo_token_scores.parquet; Kernel SHAP from the pilot run
        (B = 2M + 2048, seed 0, the main-run settings).
FINAL_worked_D1_deletion_all (MoRF curves, tie-averaged)
    existing methods: saved demos/D1_curves.csv; norm-weighted and Kernel SHAP: the unchanged evaluate_sentence on
    the CPU (scorer = CPU model), with raw attention and random words recomputed alongside as controls that must
    reproduce their saved D1 metrics (CPU vs GPU scorer, < 1e-4).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
ENV = gpu_guard.assert_rfem_env(require_cuda=False)
DS, KSHAP_DEVICE = 'agnews', 'cpu'                 # model only needed for the D1 curves (AG News), on the CPU
KSHAP_SETUP = Path(__file__).resolve().parent / 'kshap_setup.py'
exec(compile(KSHAP_SETUP.read_text(encoding='utf-8'), str(KSHAP_SETUP), 'exec'), globals())
scorer = model
S2 = S2_DIR
DSS = ['sst2', 'agnews']
COL = {'rfem_K0.0': '#4472C4', 'meghna_rfem': '#2E8B57', 'attention_rollout': '#C98A00', 'raw_attention': '#A03C96',
       'random_control': '#8C8C8C', 'norm_weighted': '#D2691E', 'kernel_shap': '#1B9E9E'}   # style rules (Sessions 1-2)
KS_NEG = '#A6611A'                                    # diverging partner of the Kernel SHAP teal (brown-white-teal)
MLABEL = {'kernel_shap': 'Kernel SHAP', 'norm_weighted': 'Norm-weighted attention', 'raw_attention': 'Raw attention',
          'meghna_rfem': "Meghna's RFEM", 'attention_rollout': 'Standard rollout', 'rfem_K0.0': 'Our RFEM (K = 0)',
          'random_control': 'Random words'}
METHODS = ['kernel_shap', 'norm_weighted', 'raw_attention', 'meghna_rfem', 'attention_rollout', 'rfem_K0.0']
plt.rcParams.update(STYLE_RC)
NUM = json.loads(NUMBERS_JSON.read_text(encoding='utf-8'))
num = {}
main = {ds: pd.read_csv(S2 / f'ALL_main_table_{ds}.csv').set_index('method') for ds in DSS}
paired = {ds: pd.read_csv(S2 / f'ALL_paired_{ds}.csv').set_index('comparison') for ds in DSS}
runtime = pd.read_csv(S2 / 'ALL_runtime.csv').set_index(['dataset', 'method'])
NTEXT = {'sst2': 872, 'agnews': 1000}


def mval(ds, m, metric):
    v = main[ds].loc[m]
    j = NUM[f'ALL_{ds}_{m}_{metric}']
    assert j['mean'] == round(float(v[metric]), 4) and j['lo'] == round(float(v[f'{metric}_ci_low']), 4) and j['n'] == v.used
    return float(v[metric]), float(v[f'{metric}_ci_low']), float(v[f'{metric}_ci_high'])


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)


# =============== 1. FINAL_main_delta_af_all_methods ===============
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.9), sharey=True)
rows = []
for c, ds in enumerate(DSS):
    ax = axes[c]
    for yi, m in enumerate(METHODS[::-1]):
        v, lo, hi = mval(ds, m, 'delta_af')
        ax.barh(yi, v, color=COL[m], height=0.62, xerr=[[v - lo], [hi - v]], capsize=2.5,
                error_kw=dict(ecolor='#333333', linewidth=0.9))
        ax.text(max(hi, 0) + 0.015, yi, f'{v:+.3f}', va='center', ha='left', fontsize=7.5, color=INK,
                fontweight='bold' if m == 'kernel_shap' else 'normal')
        rows.append(dict(dataset=ds, method=m, delta_af=v, ci_low=lo, ci_high=hi, n=int(main[ds].loc[m, 'used'])))
    rv, rlo, rhi = mval(ds, 'random_control', 'delta_af')
    rows.append(dict(dataset=ds, method='random_control', delta_af=rv, ci_low=rlo, ci_high=rhi, n=int(main[ds].loc['random_control', 'used'])))
    ax.axvline(rv, color=COL['random_control'], ls=':', lw=1.6)
    ax.text(rv + 0.012, -0.85, f'random words ({rv:+.3f})', ha='left', va='center', fontsize=7, color=MUTED)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_xlim(-0.08, 0.76); ax.set_ylim(-1.15, len(METHODS) - 0.45)
    ax.set_title(f"{DATASETS[ds]['label']} ({NTEXT[ds]:,} texts)", color=INK)
    ax.grid(axis='x', color='#E3E3E3', lw=0.6); ax.set_axisbelow(True); tidy(ax)
axes[0].set_yticks(range(len(METHODS))); axes[0].set_yticklabels([MLABEL[m] for m in METHODS[::-1]])
fig.supxlabel(r'$\Delta A^F$ (higher is better): mean over texts and 95 % bootstrap CI', fontsize=9, color=INK)
fig.tight_layout()
save_figure(fig, 'FINAL_main_delta_af_all_methods', pd.DataFrame(rows)); plt.close(fig)

# =============== 2. FINAL_main_three_metrics ===============
MET = [('dauc', 'DAUC ↓', (0.3, 0.9)), ('iauc', 'IAUC ↑', (0.7, 1.0)),
       ('delta_af', r'$\Delta A^F$ ↑', (-0.1, 0.7))]
fig, axes = plt.subplots(2, 3, figsize=(TEXTW, 4.3), sharey=True)
rows = []
for r_, ds in enumerate(DSS):
    for c, (metric, title, xl) in enumerate(MET):
        ax = axes[r_, c]
        for yi, m in enumerate(METHODS[::-1]):
            v, lo, hi = mval(ds, m, metric)
            ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt='o', color=COL[m], ms=4.5, capsize=2, lw=1.2)
            rows.append(dict(dataset=ds, metric=metric, method=m, mean=v, ci_low=lo, ci_high=hi))
        rv, rlo, rhi = mval(ds, 'random_control', metric)
        rows.append(dict(dataset=ds, metric=metric, method='random_control', mean=rv, ci_low=rlo, ci_high=rhi))
        ax.axvline(rv, color=COL['random_control'], ls=':', lw=1.4)
        ax.set_xlim(*xl); ax.set_ylim(-0.6, len(METHODS) - 0.4)
        ax.grid(axis='x', color='#E3E3E3', lw=0.6); ax.set_axisbelow(True); tidy(ax)
        ax.tick_params(axis='x', labelsize=7)
        ax.set_title(f"{DATASETS[ds]['label']}: {title}", fontsize=8, loc='left')
    axes[r_, 0].set_yticks(range(len(METHODS))); axes[r_, 0].set_yticklabels([MLABEL[m] for m in METHODS[::-1]], fontsize=7.5)
fig.text(0.98, 0.005, '↓ lower is better, ↑ higher is better; dotted = random words; whiskers = 95 % CI',
         ha='right', va='bottom', fontsize=6.8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 1))
save_figure(fig, 'FINAL_main_three_metrics', pd.DataFrame(rows)); plt.close(fig)

# =============== 3. FINAL_paired_shap ===============
PAIRS = [('kernel_shap', 'raw_attention'), ('kernel_shap', 'meghna_rfem'), ('kernel_shap', 'norm_weighted'),
         ('kernel_shap', 'random_control'), ('meghna_rfem', 'raw_attention')]
fig, ax = plt.subplots(figsize=(TEXTW, 2.7))
rows = []
MK = {'sst2': ('o', 0.17), 'agnews': ('s', -0.17)}
for yi, (a, b) in enumerate(PAIRS[::-1]):
    for ds in DSS:
        p = paired[ds].loc[f'{a} - {b}']
        j = NUM[f'ALL_{ds}_paired_{a}_minus_{b}_delta_af']
        assert j['mean'] == round(float(p.mean_diff), 4) and j['n'] == p.n and j['hi'] == round(float(p.ci_high), 4)
        mk, off = MK[ds]
        ax.errorbar(p.mean_diff, yi + off, xerr=[[p.mean_diff - p.ci_low], [p.ci_high - p.mean_diff]], fmt=mk, ms=5,
                    color=COL[a], mfc=COL[a] if ds == 'sst2' else 'white', mew=1.3, capsize=2, lw=1.2)
        ax.text(max(p.ci_high, 0) + 0.015, yi + off, f'{p.mean_diff:+.3f}  (better on {p.share_first_better:.0%})',
                va='center', fontsize=6.6, color=INK)
        rows.append(dict(dataset=ds, comparison=f'{a} - {b}', n=int(p.n), mean_diff=p.mean_diff, ci_low=p.ci_low,
                         ci_high=p.ci_high, wilcoxon_p=p.wilcoxon_p, share_first_better=p.share_first_better))
ax.axvline(0, color='#333333', lw=0.8)
ax.set_yticks(range(len(PAIRS))); ax.set_yticklabels([f'{MLABEL[a]} − {MLABEL[b].lower() if b != "meghna_rfem" else MLABEL[b]}'
                                                      for a, b in PAIRS[::-1]], fontsize=7.5)
ax.set_xlim(-0.12, 0.98); ax.set_ylim(-0.6, len(PAIRS) - 0.4)
ax.set_xlabel(r'Paired $\Delta A^F$ difference (first − second), mean and 95 % CI')
ax.grid(axis='x', color='#E3E3E3', lw=0.6); ax.set_axisbelow(True); tidy(ax)
ax.legend(handles=[Line2D([], [], marker='o', color=INK, ls='', ms=5, label='SST-2 (filled)'),
                   Line2D([], [], marker='s', color=INK, mfc='white', ls='', ms=5, label='AG News (open)')],
          frameon=False, fontsize=7, loc='lower right')
fig.tight_layout()
save_figure(fig, 'FINAL_paired_shap', pd.DataFrame(rows)); plt.close(fig)

# =============== 4. FINAL_runtime_vs_faithfulness ===============
fig, ax = plt.subplots(figsize=(TEXTW, 3.0))
rows = []
for ds in DSS:
    for m in METHODS:
        x = float(runtime.loc[(ds, m), 'median_s_per_text_gpu'])
        assert NUM[f'ALL_{ds}_{m}_runtime_median_s_gpu'] == round(x, 5)
        v, lo, hi = mval(ds, m, 'delta_af')
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt='o' if ds == 'sst2' else 's', ms=6, color=COL[m],
                    mfc=COL[m] if ds == 'sst2' else 'white', mew=1.4, capsize=2, lw=1.1)
        rows.append(dict(dataset=ds, method=m, median_s_per_text=x, delta_af=v, ci_low=lo, ci_high=hi))
ax.set_xscale('log'); ax.set_xlim(0.004, 8)
ax.axhline(0, color='#333333', lw=0.8)
ax.set_xlabel('Median seconds per text on the same GPU (log scale)'); ax.set_ylabel(r'Mean $\Delta A^F$ (higher is better)')
ax.grid(color='#E3E3E3', lw=0.6); ax.set_axisbelow(True); tidy(ax)
h = [Line2D([], [], marker='o', color=COL[m], ls='', ms=6, label=MLABEL[m]) for m in METHODS]
h += [Line2D([], [], ls='', label=''), Line2D([], [], marker='o', color=INK, ls='', ms=6, label='SST-2 (filled)'),
      Line2D([], [], marker='s', color=INK, mfc='white', ls='', ms=6, label='AG News (open)')]
ax.legend(handles=h, frameon=False, fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
save_figure(fig, 'FINAL_runtime_vs_faithfulness', pd.DataFrame(rows)); plt.close(fig)


# =============== 5. worked examples: word scores per method ===============
def cls_bar(path):
    f = pd.read_csv(path, encoding='utf-8-sig')
    return [str(t).split(':', 1)[1] for t in f.iloc[:, 0]], f.iloc[:, 1].to_numpy(float)


def words_of(tokens):
    return word_groups(tokens)


def ks_pilot(ds, sid):
    r = pd.read_csv(S2 / 'outputs' / 'pilot' / ds / 'pilot_rows.csv')
    r = r[(r.sentence_id == sid) & (r.seed == 0) & (r.budget_name == 'default')].iloc[0]
    assert r.budget == 2 * r.M + 2048
    return [w.strip() for w in r.words.split('|')], np.array(r.phi.split(), float)


def demo_scores(ds, did):
    d = pd.read_parquet(S1_DIR / 'outputs' / ds / 'C_demo_token_scores.parquet')
    return d[d.demo_id == did].sort_values('position')


# --- S9 ---
RUN9 = SST2_ROOT / '01_our_rfem' / 'outputs' / 'ours_20261019T113925_919912Z' / 'figures' / 'trdp1_style' / 'S9'
MEG9 = SST2_ROOT / '02_meghna_rfem' / 'outputs' / 'meghna_20261019T120943_277132Z' / 'figures' / 'trdp1_style' / 'S9'
z = np.load(RUN9 / 'S9_matrices.npz', allow_pickle=False)
toks9 = z['tokens'].tolist()
g9 = words_of(toks9)
w9 = [g['word'] for g in g9]
rt, rollout9 = cls_bar(RUN9 / 'S9_M2_rollout_cls_bar.csv'); assert rt == toks9
mt, meg9 = cls_bar(MEG9 / 'S9_MEGHNA_step4_cls_full_bar.csv'); assert mt == toks9
d9 = demo_scores('sst2', 'S9'); assert d9.token.tolist() == toks9
raw9_tok = z['attention'][11].mean(0)[0]
assert np.allclose(raw9_tok, d9.raw_attention.to_numpy(), atol=1e-6), 'S9 raw attention: report run vs Session 1'
S9 = {'rfem_K0.0': group_scores(z['F_K0.0'][0], g9), 'meghna_rfem': group_scores(meg9, g9),
      'raw_attention': group_scores(raw9_tok, g9), 'attention_rollout': group_scores(rollout9, g9),
      'norm_weighted': group_scores(d9.norm_weighted.to_numpy(), g9)}
assert [round(x, 3) for x in S9['rfem_K0.0']] == [.530, 0, .445, 0, 0, 0, .290, 0, .530, 0, .346, .445]   # report Table 5
assert [round(x, 3) for x in S9['meghna_rfem']][:4] == [0, .066, 0, .133] and round(S9['meghna_rfem'][6], 3) == .210
assert round(S9['raw_attention'][6], 3) == .161
kw, S9['kernel_shap'] = ks_pilot('sst2', 'S9'); assert kw == w9
TEXT9 = None
src9 = ast.parse((SST2_ROOT / '01_our_rfem' / 'source' / 'rfem_pipeline.py').read_text(encoding='utf-8-sig'))
for node in src9.body:
    if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'sentences' for t in node.targets):
        TEXT9 = dict((s, t) for s, t, _ in ast.literal_eval(node.value))['S9']

# --- D1 ---
OURS_D = SAVED_RUNS['agnews']['ours'].parent / 'demos'
MEG_D = SAVED_RUNS['agnews']['meghna'].parent / 'demos'
dg = pd.concat([pd.read_csv(OURS_D / 'D1_diagnostics.csv'), pd.read_csv(MEG_D / 'D1_diagnostics.csv').query("method == 'meghna_rfem'")])
pert = pd.read_csv(OURS_D / 'D1_perturbations.csv')
allmask = pert[pert.n_masked_groups == pert.n_masked_groups.max()].iloc[0]
w1 = [w.strip() for w in allmask.masked_words.split('|')]
D1 = {m: np.array(dg.loc[dg.method == m, 'group_scores'].iloc[0].split(), float)
      for m in ['raw_attention', 'attention_rollout', 'rfem_K0.0', 'meghna_rfem']}
d1 = demo_scores('agnews', 'D1')
g1 = words_of(d1.token.tolist()); assert [g['word'] for g in g1] == w1
D1['norm_weighted'] = group_scores(d1.norm_weighted.to_numpy(), g1)
assert np.allclose(group_scores(d1.raw_attention.to_numpy(), g1), D1['raw_attention'], atol=1e-6), 'D1 raw: saved vs Session 1'
kw, D1['kernel_shap'] = ks_pilot('agnews', 'ag_test_000497'); assert kw == w1
demo_row = load_demos('agnews').set_index('demo_id').loc['D1']
TEXT1 = demo_row.text


def worked(name, did, text, words, S, pred):
    n = len(words)
    fs = 6.6 if n <= 14 else 5.4
    fig, ax = plt.subplots(figsize=(TEXTW, 0.34 * len(METHODS) + 1.25))
    rows = []
    for i, m in enumerate(METHODS):
        row = np.asarray(S[m], float)
        if m == 'kernel_shap':                       # signed: divide by max |phi|, diverging brown-white-teal
            mx = np.abs(row).max(); rel = row / mx
            cmap, vmin = LinearSegmentedColormap.from_list('ks', [KS_NEG, '#FFFFFF', COL[m]]), -1
        else:
            mx = row.max(); rel = row / mx if mx > 0 else row
            cmap, vmin = LinearSegmentedColormap.from_list(m, ['#FFFFFF', COL[m]]), 0
        ax.imshow(rel[None, :], extent=(-.5, n - .5, i + .5, i - .5), cmap=cmap, vmin=vmin, vmax=1, aspect='auto',
                  interpolation='nearest')
        top = np.flatnonzero(row == row.max()) if row.max() > 0 else []
        for j, r in enumerate(rel):
            lab = '0' if row[j] == 0 else ('1' if r == 1 else f'{r:.2f}'.replace('0.', '.', 1))
            ax.text(j, i, lab, ha='center', va='center', fontsize=fs, color='white' if abs(r) > .62 else INK,
                    fontweight='bold' if j in top else 'normal')
        for j in top:
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.1, zorder=4))
        rows += [dict(method=m, word_index=j, word=words[j], score=float(row[j]), relative=float(rel[j]),
                      top=bool(j in top)) for j in range(n)]
        num[f'ALL_worked_{did}_{m}_top_word'] = ' / '.join(words[j] for j in top)
    ax.set_xlim(-.5, n - .5); ax.set_ylim(len(METHODS) - .5, -.5)
    ax.set_yticks(range(len(METHODS)), [MLABEL[m] for m in METHODS], fontsize=7.2)
    for t, m in zip(ax.get_yticklabels(), METHODS):
        t.set_color(COL[m]); t.set_fontweight('bold')
    ax.set_xticks(range(n), words, fontsize=7 if n <= 14 else 6.3, rotation=35, ha='right', rotation_mode='anchor')
    ax.set_xticks(np.arange(-.5, n), minor=True); ax.set_yticks(np.arange(-.5, len(METHODS)), minor=True)
    ax.grid(which='minor', color='white', lw=1.2); ax.tick_params(which='both', length=0)
    ax.set_title(textwrap.fill(f'{did} (predicted: {pred}): {text}', 88), fontsize=7.6, loc='left', fontweight='bold')
    fig.text(0.01, -0.01, 'Each row divided by its own maximum; boxed = top word. Kernel SHAP is signed: divided by '
             'max |φ|, brown = negative (supports another class).', fontsize=6.5, color=MUTED, ha='left', va='top')
    fig.tight_layout()
    save_figure(fig, name, pd.DataFrame(rows)); plt.close(fig)


worked('FINAL_worked_S9_all_methods', 'S9', TEXT9, w9, S9, 'negative')
worked('FINAL_worked_D1_all_methods', 'D1', TEXT1, w1, D1, AG_CLASS_NAMES[int(d1.predicted_class.iloc[0])])

# =============== 6. FINAL_worked_D1_deletion_all ===============
ps_saved = pd.concat([pd.read_csv(OURS_D / 'D1_per_sentence.csv'),
                      pd.read_csv(MEG_D / 'D1_per_sentence.csv').query("method == 'meghna_rfem'")]).set_index('method')
cv_saved = pd.concat([pd.read_csv(OURS_D / 'D1_curves.csv'), pd.read_csv(MEG_D / 'D1_curves.csv').query("method == 'meghna_rfem'")])

inputs = tokenizer(TEXT1, return_tensors='pt')
with torch.no_grad():
    probs = model(**inputs).logits.softmax(-1)[0]
tok1 = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
assert tok1 == d1.token.tolist()
ks_tok = torch.zeros(len(tok1), dtype=torch.float64)
for wi, g in enumerate(g1):
    ks_tok[g['positions'][0]] = float(D1['kernel_shap'][wi])
TOKSC = {'norm_weighted': torch.tensor(d1.norm_weighted.to_numpy()), 'kernel_shap': ks_tok,
         'raw_attention': torch.tensor(d1.raw_attention.to_numpy())}


def explanation_token_scores(r):          # this computation only: the three maps above
    return TOKSC


def explanation_runtime(timing):
    return {}


r1 = dict(sid='D1', text=TEXT1, label=int(demo_row.label), tokens=tok1, input_ids=inputs['input_ids'][0],
          probabilities=probs, prediction=int(probs.argmax()), timing={})
res = evaluate_sentence(r1)
per1 = collapse_metrics(res['metrics']).set_index('method')
for m in ['raw_attention', 'random_control']:          # controls: CPU recomputation must equal the saved D1 metrics
    for metric in METRICS:
        assert abs(per1.loc[m, metric] - ps_saved.loc[m, metric]) < 1e-4, (m, metric, per1.loc[m, metric], ps_saved.loc[m, metric])


def morf_curve(cv, m, status):
    c = cv[(cv.method == m) & (cv.direction == 'deletion_morf')]
    if m == 'random_control':
        pass
    elif status == 'strict':
        c = c[c.order_id == 'position_ties']
    else:
        c = c[c.order_id.str.startswith('random_ties')]
    g = c.groupby('m').agg(q=('q', 'first'), probability=('probability', 'mean'))
    return g.q.to_numpy(), g.probability.to_numpy()


fig, ax = plt.subplots(figsize=(TEXTW, 3.0))
rows = []
for m in METHODS + ['random_control']:
    if m in ('norm_weighted', 'kernel_shap'):
        q, p = morf_curve(res['curves'], m, per1.loc[m, 'status']); dauc = float(per1.loc[m, 'dauc'])
    else:
        q, p = morf_curve(cv_saved, m, ps_saved.loc[m, 'status']); dauc = float(ps_saved.loc[m, 'dauc'])
    assert abs(np.trapezoid(p, q) - dauc) < 1e-9, (m, np.trapezoid(p, q), dauc)     # tie-averaged curve <-> DAUC
    num[f'ALL_worked_D1_{m}_dauc'] = round(dauc, 4)
    ax.plot(q, p, color=COL[m], lw=2.2 if m == 'kernel_shap' else 1.4, ls=':' if m == 'random_control' else '-',
            marker='o' if m == 'kernel_shap' else None, ms=2.5, label=f'{MLABEL[m]} (DAUC {dauc:.3f})', zorder=5 if m == 'kernel_shap' else 3)
    rows += [dict(method=m, q=float(a), probability=float(b), dauc=dauc) for a, b in zip(q, p)]
ax.set_xlabel('Fraction of words masked, most relevant first (q = m / M)')
ax.set_ylabel(f'p(predicted class = {AG_CLASS_NAMES[r1["prediction"]]})')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.grid(color='#E3E3E3', lw=0.6); ax.set_axisbelow(True); tidy(ax)
ax.legend(frameon=False, fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
ax.set_title(f'D1 deletion curves (MoRF), tie-averaged; M = {len(w1)} words', loc='left')
fig.tight_layout()
save_figure(fig, 'FINAL_worked_D1_deletion_all', pd.DataFrame(rows)); plt.close(fig)

update_numbers(num)
print(json.dumps(num, indent=1))
print('figures written')
