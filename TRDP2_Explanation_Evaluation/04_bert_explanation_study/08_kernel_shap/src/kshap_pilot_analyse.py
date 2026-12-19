"""Step 7 analysis (CPU only): pilot checks, budget decision, runtime estimate, subset decision, figure.

    <rfem python> 04_kernel_shap\\kshap_pilot_analyse.py

Reads outputs/pilot/{sst2,agnews}/ (written by kshap_pilot.py). Writes outputs/pilot/pilot_decision.json,
final_figures/FINAL_shap_pilot_checks.{pdf,png,csv}, SHAP_pilot_* keys in final_numbers.json and, only if the
AG News estimate exceeds 2.5 h, agnews_subset500_seed42.csv.
Decision rules (prompt, section 3):
  budget: smallest B in {512, 2M+2048} whose AG News mean Delta A^F differs from B = 4096 by < 0.01 AND whose
          seed stability (median Spearman, seed 0 vs 1) is >= 0.9; otherwise 2M + 2048.
          Stability is computed over the texts that are sampled at that budget (exact texts are identical for any
          seed, which would inflate it); the all-text median is reported too.
  subset: AG News estimate <= 2.5 h -> all 1,000 texts; otherwise a stratified 500 (125 per topic, seed 42).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *
ENV = gpu_guard.assert_rfem_env(require_cuda=False)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kshap_core

S2 = Path(__file__).resolve().parent
P = S2 / 'outputs' / 'pilot'
SEED = 42
N_FULL = {'sst2': 872, 'agnews': 1000}
LIMIT_H = 2.5
KS_COLOR = '#1B9E9E'


def json_save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v)),
                          encoding='utf-8')


def boot_ci(x, seed=0, draws=2000):
    x = np.asarray(x, float)
    rng = np.random.default_rng([SEED, 7, seed])
    m = x[rng.integers(0, len(x), size=(draws, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


rows = {ds: pd.read_csv(P / ds / 'pilot_rows.csv') for ds in ('sst2', 'agnews')}
for ds, r in rows.items():
    st = json.loads((P / ds / 'STATUS.json').read_text(encoding='utf-8'))
    assert st['complete'] and r.sentence_id.nunique() == 31, (ds, st)
    # 1. additivity on every text, every budget, every seed
    assert (r.additivity_error < 1e-5).all(), r.additivity_error.max()
    assert ((r.fx - r.p_original_cpu).abs() < 1e-4).all()
    assert (r['rank'] == (r.M - 1).clip(lower=0)).all(), 'rank-deficient regression'


def stability(r, bname):
    """Spearman between the seed-0 and seed-1 word scores, per text (texts with M >= 3)."""
    out = []
    for sid, f in r[r.budget_name == bname].groupby('sentence_id'):
        a, b = (np.array(f[f.seed == s].phi.iloc[0].split(), float) for s in (0, 1))
        if len(a) >= 3:
            out.append(dict(sentence_id=sid, exact=bool(f.exact.iloc[0]), M=int(f.M.iloc[0]),
                            spearman=float(scipy.stats.spearmanr(a, b).statistic),
                            pearson=float(np.corrcoef(a, b)[0, 1]), same_top1=bool(a.argmax() == b.argmax()),
                            top3_overlap=len(set(np.argsort(-a)[:3]) & set(np.argsort(-b)[:3])) / 3))
    return pd.DataFrame(out)


num, checks = {}, {}
# ---- per-budget table (AG News sweep) and SST-2 default ----
sweep = []
for ds, r in rows.items():
    for bname in r.budget_name.unique():
        f0 = r[(r.budget_name == bname) & (r.seed == 0)]
        ev = f0[f0.ks_evaluable.astype(str).str.lower() == 'true']
        stab = stability(r, bname)
        s_samp = stab[~stab.exact]
        lo, hi = boot_ci(ev.ks_delta_af)
        sweep.append(dict(dataset=ds, budget_name=bname, mean_budget=float(f0.budget.mean()),
                          n_texts=len(f0), n_evaluable=len(ev), n_exact=int(f0.exact.sum()),
                          delta_af_mean=float(ev.ks_delta_af.mean()), delta_af_ci_low=lo, delta_af_ci_high=hi,
                          random_delta_af_mean=float(ev.rnd_delta_af.mean()),
                          shap_s_median=float((f0.kernel_shap_s + f0.forward_s).median()),
                          shap_s_mean=float((f0.kernel_shap_s + f0.forward_s).mean()),
                          eval_s_mean=float(f0.eval_s.mean()), row_s_mean=float(f0.row_wall_s.mean()),
                          n_unique_mean=float(f0.n_unique.mean()),
                          stability_median_sampled=float(s_samp.spearman.median()) if len(s_samp) else np.nan,
                          stability_n_sampled=len(s_samp), stability_median_all=float(stab.spearman.median()),
                          stability_min_sampled=float(s_samp.spearman.min()) if len(s_samp) else np.nan,
                          seed_pearson_median_sampled=float(s_samp.pearson.median()) if len(s_samp) else np.nan,
                          seed_same_top1_share_sampled=float(s_samp.same_top1.mean()) if len(s_samp) else np.nan,
                          seed_top3_overlap_mean_sampled=float(s_samp.top3_overlap.mean()) if len(s_samp) else np.nan))
sweep = pd.DataFrame(sweep)
sweep.to_csv(P / 'pilot_budget_table.csv', index=False)
pd.set_option('display.width', 250)
print(sweep.round(4).to_string())

# ---- budget decision (AG News) ----
ag = sweep[sweep.dataset == 'agnews'].set_index('budget_name')
ref = ag.loc['B4096', 'delta_af_mean']
# same evaluable texts at every budget? (the map changes, the evaluable flag can too) -> also paired comparison
a = rows['agnews']
piv = a[a.seed == 0].pivot(index='sentence_id', columns='budget_name', values='ks_delta_af')
chosen, reason = None, None
for b in ['B512', 'default']:
    d_mean = abs(ag.loc[b, 'delta_af_mean'] - ref)
    ok = d_mean < 0.01 and ag.loc[b, 'stability_median_sampled'] >= 0.9
    checks[f'budget_{b}'] = dict(abs_delta_af_diff_vs_4096=float(d_mean),
                                 paired_mean_diff_vs_4096=float((piv[b] - piv['B4096']).mean()),
                                 stability_median_sampled=float(ag.loc[b, 'stability_median_sampled']), qualifies=bool(ok))
    if ok and chosen is None:
        chosen, reason = b, (f'smallest budget with |mean dAF - mean dAF(4096)| = {d_mean:.4f} < 0.01 and '
                             f'stability {ag.loc[b, "stability_median_sampled"]:.3f} >= 0.9')
if chosen is None:
    chosen, reason = 'default', 'no budget qualified; rule says use 2M + 2048'
print('\nbudget checks:', json.dumps(checks, indent=1)); print('CHOSEN:', chosen, '-', reason)

# ---- runtime estimate at the chosen budget (shap + forward + unchanged evaluation, per text) ----
est = {}
for ds, r in rows.items():
    b = chosen if chosen in set(r.budget_name) else 'default'
    if ds == 'sst2' and chosen == 'B512':
        b = None                                   # SST-2 pilot ran only 2M+2048: estimate scaled below
    f = r[(r.budget_name == (b or 'default')) & (r.seed == 0)]
    per_text = (f.kernel_shap_s + f.forward_s + f.eval_s).to_numpy()
    if b is None:   # scale the SHAP part by the AG News ratio of 512 to default
        ratio = ag.loc['B512', 'shap_s_mean'] / ag.loc['default', 'shap_s_mean']
        per_text = ((f.kernel_shap_s + f.forward_s) * ratio + f.eval_s).to_numpy()
    lo, hi = boot_ci(per_text, seed=11)
    est[ds] = dict(budget=b or 'B512 (scaled)', per_text_mean_s=float(per_text.mean()), per_text_ci_high_s=hi,
                   full_hours_mean=float(per_text.mean() * N_FULL[ds] / 3600),
                   full_hours_upper=float(hi * N_FULL[ds] / 3600 * 1.10))      # +10 % for checkpoints/overhead
print('\nruntime estimate:', json.dumps(est, indent=1))
run_all = est['agnews']['full_hours_upper'] <= LIMIT_H
subset_note = None
if not run_all:
    m = load_texts('agnews')
    sub = (m.groupby('label', group_keys=False)
             .apply(lambda g: g.sample(n=125, random_state=SEED)).sort_values('sentence_id'))
    assert len(sub) == 500 and (sub.label.value_counts() == 125).all()
    sub[['sentence_id', 'label']].to_csv(S2 / 'agnews_subset500_seed42.csv', index=False)
    subset_note = 'agnews_subset500_seed42.csv written'

# ---- exact check and shap cross-check (SST-2) ----
ex = pd.read_csv(P / 'sst2' / 'exact_check.csv')
xs = pd.read_csv(P / 'sst2' / 'shap_crosscheck.csv') if (P / 'sst2' / 'shap_crosscheck.csv').is_file() else None
assert (ex.exact_vs_formula < 1e-9).all()
if xs is not None:
    assert (xs.max_abs_diff_vs_ours_exact < 1e-6).all(), xs
    assert ((xs.shap_expected_value - xs.our_phi0).abs() < 1e-6).all()
stab_sst = stability(rows['sst2'], 'default')
stab_ag = stability(rows['agnews'], chosen)
decision = dict(chosen_budget=chosen, chosen_budget_rule=('2M + 2048' if chosen == 'default' else chosen),
                reason=reason, budget_checks=checks, runtime_estimate=est, agnews_run='all 1000' if run_all else 'subset 500',
                agnews_reason=(f"estimated {est['agnews']['full_hours_upper']:.2f} h (upper, +10 %) "
                               f"{'<=' if run_all else '>'} {LIMIT_H} h"), subset=subset_note,
                exact_check=ex.to_dict('records'), shap_crosscheck=None if xs is None else xs.to_dict('records'),
                stability_sst2_default=dict(median_sampled=float(stab_sst[~stab_sst.exact].spearman.median()),
                                            n_sampled=int((~stab_sst.exact).sum()),
                                            median_all=float(stab_sst.spearman.median())),
                additivity_max={ds: float(r.additivity_error.max()) for ds, r in rows.items()})
json_save(P / 'pilot_decision.json', decision)

# ---- figure FINAL_shap_pilot_checks ----
B_ORDER = ['B512', 'default', 'B4096']
B_LABEL = {'B512': '512', 'default': '2M + 2048', 'B4096': '4096'}
agp = ag.loc[B_ORDER].reset_index()
plt.rcParams.update(STYLE_RC)
fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.6), gridspec_kw=dict(wspace=0.6))
x = np.arange(3)                                          # categorical positions; tick labels give the budgets
xt = ['512', f'2M+2048\n(mean {agp.mean_budget[1]:.0f})', '4096']
ax = axes[0]
ax.axhspan(ref - 0.01, ref + 0.01, color=KS_COLOR, alpha=0.15, lw=0)
ax.text(2.35, agp.delta_af_ci_low.min(), 'shaded: ±0.01\nof B = 4096', fontsize=6.5, color=MUTED, ha='right', va='bottom')
ax.errorbar(x, agp.delta_af_mean, yerr=[agp.delta_af_mean - agp.delta_af_ci_low, agp.delta_af_ci_high - agp.delta_af_mean],
            color=KS_COLOR, marker='o', ms=5, lw=1.6, capsize=3)
ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=7); ax.set_xlim(-0.4, 2.4)
ax.set_xlabel('Budget B'); ax.set_ylabel(r'Mean $\Delta A^F$ (AG News pilot)')
ax.set_title('a  ΔAᶠ vs budget', loc='left')
ax = axes[1]
ax.plot(x, agp.shap_s_median, color=KS_COLOR, marker='o', ms=5, lw=1.6)
ax.set_xticks(x); ax.set_xticklabels(xt, fontsize=7); ax.set_xlim(-0.4, 2.4)
ax.set_ylim(0, None)
ax.set_xlabel('Budget B'); ax.set_ylabel('Median seconds per text')
ax.set_title('b  Runtime', loc='left')
ax = axes[2]
bins = np.linspace(min(0.5, stab_sst.spearman.min(), stab_ag.spearman.min()), 1, 21)
ax.hist(stab_sst[~stab_sst.exact].spearman, bins=bins, color=KS_COLOR, alpha=0.45, label='SST-2', edgecolor='white', lw=0.5)
ax.hist(stab_ag[~stab_ag.exact].spearman, bins=bins, histtype='step', color=INK, lw=1.3, label='AG News')
ax.axvline(0.9, color=MUTED, ls=':', lw=1)
ax.set_xlabel('Spearman, seed 0 vs 1'); ax.set_ylabel('Texts (sampled only)')
ax.set_title('c  Seed stability', loc='left'); ax.legend(frameon=False, fontsize=7, loc='upper left')
for a_ in axes:
    a_.spines[['top', 'right']].set_visible(False)
plotted = pd.concat([agp.assign(panel='a_b')[['panel', 'budget_name', 'mean_budget', 'delta_af_mean', 'delta_af_ci_low',
                                              'delta_af_ci_high', 'shap_s_median', 'stability_median_sampled']],
                     stab_sst.assign(panel='c', dataset='sst2', budget_name='default'),
                     stab_ag.assign(panel='c', dataset='agnews', budget_name=chosen)], ignore_index=True)
# assert plotted numbers against the saved table
saved = pd.read_csv(P / 'pilot_budget_table.csv').query("dataset == 'agnews'").set_index('budget_name')
for b in B_ORDER:
    assert np.isclose(saved.loc[b, 'delta_af_mean'], ag.loc[b, 'delta_af_mean'])
    assert np.isclose(saved.loc[b, 'shap_s_median'], ag.loc[b, 'shap_s_median'])
save_figure(fig, 'FINAL_shap_pilot_checks', plotted)
plt.close(fig)

# ---- numbers ----
for b in B_ORDER:
    for k in ('delta_af_mean', 'delta_af_ci_low', 'delta_af_ci_high', 'shap_s_median', 'stability_median_sampled', 'mean_budget'):
        num[f'SHAP_pilot_agnews_{b}_{k}'] = float(ag.loc[b, k])
s = sweep[sweep.dataset == 'sst2'].iloc[0]
for k in ('delta_af_mean', 'delta_af_ci_low', 'delta_af_ci_high', 'shap_s_median', 'stability_median_sampled', 'n_exact'):
    num[f'SHAP_pilot_sst2_default_{k}'] = float(s[k])
num.update(SHAP_pilot_chosen_budget=decision['chosen_budget_rule'], SHAP_pilot_agnews_run=decision['agnews_run'],
           SHAP_pilot_agnews_est_hours_upper=est['agnews']['full_hours_upper'],
           SHAP_pilot_sst2_est_hours_upper=est['sst2']['full_hours_upper'],
           SHAP_pilot_exact_check_spearman_median=float(ex.spearman.median()),
           SHAP_pilot_exact_check_spearman_min=float(ex.spearman.min()),
           SHAP_pilot_exact_check_max_abs_dphi=float(ex.max_abs_dphi.max()),
           SHAP_pilot_additivity_max=float(max(decision['additivity_max'].values())))
if xs is not None:
    num['SHAP_pilot_shap_lib_max_abs_diff'] = float(xs.max_abs_diff_vs_ours_exact.max())
update_numbers(num)
print('\nexact check:\n', ex.round(4).to_string()); print('\nshap cross-check:\n', None if xs is None else xs.to_string())
print('\nDECISION:', json.dumps({k: decision[k] for k in ('chosen_budget_rule', 'reason', 'agnews_run', 'agnews_reason',
                                                          'stability_sst2_default')}, indent=1))
