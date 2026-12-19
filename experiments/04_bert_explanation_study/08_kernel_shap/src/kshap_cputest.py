"""Step 6: CPU test of our Kernel SHAP on one short text per dataset (no GPU, no lock needed).

    <rfem python> 04_kernel_shap\\kshap_cputest.py sst2|agnews

Text: SST-2 = worked example S9; AG News = the first frozen main-sample text with 12 <= M <= 14 words
(sampled at the default budget, yet small enough for a full exact reference on the CPU).
Checks (asserted):
  1. synthetic self-test of the estimator (kshap_core.self_test)
  2. additivity |phi_0 + sum phi - f(x)| < 1e-5 for the default-budget (sampled) and the exact run
  3. exact enumeration == Shapley formula on the same game table (< 1e-9)
  4. phi_0 = f(all words masked) and f(x) = CPU probability of the predicted class (< 1e-4)
  5. the unchanged evaluate_sentence runs on the Kernel SHAP map; word scores survive the token -> word round trip
Reported: Spearman(sampled, exact) and max |delta phi|, runtimes, DAUC / IAUC / Delta A^F of this one text.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *                       # all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

DS, KSHAP_DEVICE = sys.argv[1], 'cpu'
assert DS in ('sst2', 'agnews')
if gpu_guard.thermal_stop_requested():
    raise SystemExit('THERMAL_STOP.flag exists; let the laptop cool first.')
KSHAP_SETUP = Path(__file__).resolve().parent / 'kshap_setup.py'
exec(compile(KSHAP_SETUP.read_text(encoding='utf-8'), str(KSHAP_SETUP), 'exec'), globals())
scorer = model                                 # CPU test: the scorer is the CPU model itself
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
OUT = S2_DIR / 'outputs' / 'step6_cputest'
OUT.mkdir(parents=True, exist_ok=True)

print('1. synthetic self-test'); kshap_core.self_test()

if DS == 'sst2':
    sid, text = 'S9', dict((s, t) for s, t, _ in source_assignment('sentences'))['S9']
else:
    m = load_texts('agnews')
    nw = m.text.map(lambda t: len(word_groups(tokenizer.convert_ids_to_tokens(tokenizer(t)['input_ids']))))
    row = m[(nw >= 12) & (nw <= 14)].iloc[0]
    sid, text = row.sentence_id, row.text
print(f'\n{DS}: {sid}: {text}')

t0 = time.perf_counter(); r = analyse_kshap(sid, text, None); t_sampled = time.perf_counter() - t0
ks = r['kshap']
M = ks['M']
print(f"M = {M} words, budget B = {ks['budget']}, exact = {ks['exact']}, draws {ks['n_draws']}, "
      f"unique coalitions {ks['n_unique']}, model calls {ks['n_model_calls']}, rank {ks['rank']}/{M - 1}, "
      f"{r['timing']['kernel_shap_s']:.1f} s")
assert ks['additivity_error'] < ADDITIVITY_TOL and ks['rank'] == M - 1
assert abs(ks['fx'] - float(r['probabilities'][r['prediction']])) < PROB_TOLERANCE

t0 = time.perf_counter(); rx = analyse_kshap(sid, text, None, mode='exact'); t_exact = time.perf_counter() - t0
kx = rx['kshap']
assert kx['exact'] and kx['n_unique'] == 2 ** M - 2 and kx['additivity_error'] < ADDITIVITY_TOL
formula = kshap_core.shapley_formula(kx['table'], M)
err_formula = float(np.abs(kx['phi'] - formula).max())
assert err_formula < 1e-9, err_formula
assert abs(kx['phi0'] - ks['phi0']) < 1e-9 and abs(kx['fx'] - ks['fx']) < 1e-9
# phi_0 = f(all words masked): compare with a direct scorer call on the fully masked input
ids_all = masked_input_ids(r['input_ids'], r['groups'], frozenset(range(M)))
assert abs(float(score_inputs([ids_all])[0, r['prediction']]) - ks['phi0']) < 1e-6
rho = float(scipy.stats.spearmanr(ks['phi'], kx['phi']).statistic)
dmax = float(np.abs(ks['phi'] - kx['phi']).max())
top_same = int(np.argmax(ks['phi']) == np.argmax(kx['phi']))

print(f"\n2-4. additivity sampled {ks['additivity_error']:.1e}, exact {kx['additivity_error']:.1e}; "
      f"exact vs Shapley formula {err_formula:.1e}; phi0 = f(all masked) = {ks['phi0']:.4f}; f(x) = {ks['fx']:.4f} "
      f"(class {r['prediction']} = {CLASS_NAMES[r['prediction']]})")
print(f"   sampled vs exact: Spearman {rho:.4f}, max |delta phi| {dmax:.4f}, same top word {bool(top_same)}; "
      f"exact enumeration {kx['n_unique']} coalitions in {rx['timing']['kernel_shap_s']:.1f} s")
words = pd.DataFrame(dict(word=[g['word'] for g in r['groups']], phi_sampled=ks['phi'], phi_exact=kx['phi'],
                          phi_formula=formula))
words['rank_sampled'] = words.phi_sampled.rank(ascending=False, method='first').astype(int)
words['rank_exact'] = words.phi_exact.rank(ascending=False, method='first').astype(int)
print(words.round(4).to_string())

res = evaluate_sentence(r)                     # unchanged protocol (CPU scorer here)
per = collapse_metrics(res['metrics'])
diag = map_diagnostics_kshap(r)[0]
show = per[per.method.isin(['kernel_shap', 'random_control'])][['method', 'status', 'dauc', 'iauc', 'delta_af', 'evaluable']]
print('\n5. evaluate_sentence on the sampled map:'); print(show.round(4).to_string(index=False))
assert set(per.method) >= {'kernel_shap', 'random_control'} and per.loc[per.method == 'kernel_shap', 'evaluable'].all()

summary = dict(dataset=DS, sentence_id=sid, text=text, M=M, budget=ks['budget'], sampled_exact_flag=ks['exact'],
               n_draws=ks['n_draws'], n_unique=ks['n_unique'], rank=ks['rank'], target_class=r['prediction'],
               phi0=ks['phi0'], fx=ks['fx'], additivity_sampled=ks['additivity_error'],
               additivity_exact=kx['additivity_error'], exact_vs_formula_max_err=err_formula,
               spearman_sampled_vs_exact=rho, max_abs_dphi=dmax, same_top_word=bool(top_same),
               kernel_shap_s_sampled=r['timing']['kernel_shap_s'], kernel_shap_s_exact=rx['timing']['kernel_shap_s'],
               metrics=show.to_dict('records'), env=ENV, device='cpu', threads=torch.get_num_threads(),
               all_asserts_passed=True)
words.to_csv(OUT / f'{DS}_{sid}_word_scores.csv', index=False)
json_save(OUT / f'{DS}_{sid}_summary.json', summary)
print(f'\nall asserts passed; saved to {OUT}')
