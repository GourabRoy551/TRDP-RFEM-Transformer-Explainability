"""Step 7: Kernel SHAP pilot on the GPU (section 3 of FINAL_02_KERNEL_SHAP_PROMPT.md).

    <rfem python> 04_kernel_shap\\kshap_pilot.py sst2|agnews  > final_logs\\step7_pilot_<ds>.log

Texts: the first 30 IDs of the frozen sample + the worked example (S9 for SST-2, D1 for AG News) = 31 texts.
Per text (all asserted: additivity < 1e-5 inside analyse_kshap):
  sst2  : budget B = 2M + 2048, seeds 0 and 1; unchanged evaluate_sentence on seed 0.
          + exact check: 5 texts with M <= 10, sampled (forced, B = 2M + 2048) vs exact enumeration.
          + shap.KernelExplainer cross-check on 3 short texts (same game, full enumeration, no l1 regularisation).
  agnews: budgets {512, 2M + 2048, 4096}, seeds 0 and 1 each; unchanged evaluate_sentence on seed 0 of each budget.
Rows are appended per text (resume skips finished texts). GPU job under gpu_guard.GpuJob + both watchdogs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *                       # all libraries before any CUDA call
try:
    import shap                               # optional cross-check; imported before CUDA (WinError 6714)
except Exception:
    shap = None
ENV = gpu_guard.assert_rfem_env()

DS, KSHAP_DEVICE = sys.argv[1], 'cuda'
assert DS in ('sst2', 'agnews')
KSHAP_SETUP = Path(__file__).resolve().parent / 'kshap_setup.py'
exec(compile(KSHAP_SETUP.read_text(encoding='utf-8'), str(KSHAP_SETUP), 'exec'), globals())
OUT = S2_DIR / 'outputs' / 'pilot' / DS
OUT.mkdir(parents=True, exist_ok=True)
if not outer_watchdog_alive():
    raise SystemExit('final_logs/watchdog_log.csv is not growing: start final_tools\\final_watchdog.py first.')

BUDGETS = {'sst2': ['default'], 'agnews': ['B512', 'default', 'B4096']}[DS]
BUDGET_VALUE = {'B512': lambda M: 512, 'default': kshap_core.default_budget, 'B4096': lambda M: 4096}
SEEDS = [0, 1]

texts = load_texts(DS).head(30)
if DS == 'sst2':
    demo = pd.DataFrame([dict(sentence_id='S9', text=dict((s, t) for s, t, _ in source_assignment('sentences'))['S9'],
                              label=0)])                                     # S9 is a NEG demonstration sentence
else:
    demo = load_demos('agnews').query("demo_id == 'D1'")[['sentence_id', 'text', 'label']]
texts = pd.concat([texts, demo], ignore_index=True)
assert texts.sentence_id.is_unique and len(texts) == 31

ROWS = OUT / 'pilot_rows.csv'
done = set(pd.read_csv(ROWS).sentence_id) if ROWS.is_file() else set()


def shap_row(sid, bname, seed, r):
    ks = r['kshap']
    return dict(sentence_id=sid, budget_name=bname, seed=seed, M=ks['M'], n_tokens=len(r['tokens']),
                budget=ks['budget'], exact=ks['exact'], n_draws=ks['n_draws'], n_unique=ks['n_unique'],
                n_model_calls=ks['n_model_calls'], rank=ks['rank'], phi0=ks['phi0'], fx=ks['fx'],
                p_original_cpu=float(r['probabilities'][r['prediction']]), target_class=r['prediction'],
                additivity_error=ks['additivity_error'], kernel_shap_s=r['timing']['kernel_shap_s'],
                forward_s=r['timing']['forward_s'], phi=' '.join(f'{x:.17g}' for x in ks['phi']),
                words=' | '.join(g['word'] for g in r['groups']))


def eval_row(r):
    t0 = time.perf_counter()
    res = evaluate_sentence(r)
    eval_s = time.perf_counter() - t0
    per = collapse_metrics(res['metrics']) if len(res['metrics']) else pd.DataFrame()
    out = dict(eval_s=eval_s, scoring_s=res['timing']['scoring_s'], unique_inputs=res['timing'].get('unique_inputs'))
    for method, tag in [('kernel_shap', 'ks'), ('random_control', 'rnd')]:
        f = per[per.method == method] if len(per) else per
        for k in ('dauc', 'iauc', 'delta_af', 'evaluable', 'status'):
            out[f'{tag}_{k}'] = f[k].iloc[0] if len(f) else np.nan
    return out


t_start = time.time()
status = dict(dataset=DS, n_texts=len(texts), stopped_reason=None)
with gpu_guard.GpuJob(f'04_kernel_shap/kshap_pilot.py {DS}'):
    watchdog = start_watchdog(OUT / 'temperature_log.csv')
    scorer = copy.deepcopy(model).to(SCORE_DEVICE).eval()
    try:
        # ---- main pilot loop ----
        for k, row in enumerate(texts.itertuples(index=False)):
            if watchdog.tripped():
                status['stopped_reason'] = f'thermal watchdog: {watchdog.reason}'
                break
            if row.sentence_id in done:
                continue
            rows = []
            for bname in BUDGETS:
                for seed in SEEDS:
                    t0 = time.perf_counter()
                    r = analyse_kshap(row.sentence_id, row.text, int(row.label),
                                      budget=BUDGET_VALUE[bname](0) if bname != 'default' else None, seed_rep=seed)
                    if bname == 'default':
                        assert r['kshap']['budget'] == kshap_core.default_budget(r['kshap']['M'])
                    sr = shap_row(row.sentence_id, bname, seed, r)
                    if seed == 0:
                        sr.update(eval_row(r))
                    sr['row_wall_s'] = time.perf_counter() - t0
                    rows.append(sr)
            pd.DataFrame(rows).to_csv(ROWS, mode='a', header=not ROWS.is_file(), index=False)
            d = rows[[x['budget_name'] for x in rows].index('default')]
            print(f"{k + 1:2d}/{len(texts)} {row.sentence_id} M={d['M']:3d} exact={d['exact']!s:5} "
                  f"shap {d['kernel_shap_s']:.2f}s eval {d['eval_s']:.2f}s dAF {d['ks_delta_af']:.3f} | "
                  f"{watchdog.status_text()}", flush=True)

        # ---- SST-2 extras: exact check and shap cross-check ----
        if DS == 'sst2' and status['stopped_reason'] is None and not (OUT / 'exact_check.csv').is_file():
            pool = load_texts('sst2')
            ex_rows, xs_rows = [], []
            for row in pool.itertuples(index=False):
                if len(ex_rows) == 5:
                    break
                M = len(word_groups(tokenizer.convert_ids_to_tokens(tokenizer(row.text)['input_ids'])))
                if not (5 <= M <= 10):
                    continue
                rs = analyse_kshap(row.sentence_id, row.text, int(row.label), mode='sampled')
                rx = analyse_kshap(row.sentence_id, row.text, int(row.label), mode='exact')
                ps, px = rs['kshap']['phi'], rx['kshap']['phi']
                err_f = float(np.abs(px - kshap_core.shapley_formula(rx['kshap']['table'], M)).max())
                assert err_f < 1e-9, err_f
                ex_rows.append(dict(sentence_id=row.sentence_id, M=M, budget=rs['kshap']['budget'],
                                    n_unique_sampled=rs['kshap']['n_unique'],
                                    spearman=float(scipy.stats.spearmanr(ps, px).statistic),
                                    max_abs_dphi=float(np.abs(ps - px).max()), same_top=bool(ps.argmax() == px.argmax()),
                                    exact_vs_formula=err_f))
                if shap is not None and len(xs_rows) < 3:      # shap.KernelExplainer on the same game
                    ids, groups, c = rx['input_ids'], rx['groups'], rx['prediction']
                    game = lambda Z: score_coalition_inputs(
                        [masked_input_ids(ids, groups, frozenset(np.flatnonzero(z == 0).tolist())) for z in Z])[:, c]
                    expl = shap.KernelExplainer(lambda Z: game(np.asarray(Z).round().astype(np.int8)),
                                                np.zeros((1, M)), link='identity')
                    sv = np.asarray(expl.shap_values(np.ones((1, M)), nsamples=2 ** M, l1_reg=False, silent=True)).reshape(-1)
                    xs_rows.append(dict(sentence_id=row.sentence_id, M=M, max_abs_diff_vs_ours_exact=float(np.abs(sv - px).max()),
                                        shap_expected_value=float(np.ravel(expl.expected_value)[0]), our_phi0=rx['kshap']['phi0'],
                                        shap_version=shap.__version__))
            assert len(ex_rows) == 5, 'fewer than 5 SST-2 texts with 5 <= M <= 10'
            pd.DataFrame(ex_rows).to_csv(OUT / 'exact_check.csv', index=False)
            if xs_rows:
                pd.DataFrame(xs_rows).to_csv(OUT / 'shap_crosscheck.csv', index=False)
            print(pd.DataFrame(ex_rows).round(4).to_string()); print(pd.DataFrame(xs_rows).to_string())
    finally:
        watchdog.stop()
        del scorer
        torch.cuda.empty_cache()
        status.update(completed=int(pd.read_csv(ROWS).sentence_id.nunique()) if ROWS.is_file() else 0,
                      wall_s_this_session=time.time() - t_start, peak_temperatures_c=dict(watchdog.peak),
                      finished_utc=datetime.now(timezone.utc).isoformat(), env=ENV, kshap_batch=KSHAP_BATCH)
        status['complete'] = status['completed'] == len(texts) and status['stopped_reason'] is None
        json_save(OUT / 'STATUS.json', status)
if status['stopped_reason']:
    raise SystemExit(f"Stopped: {status['stopped_reason']}. Finished texts are saved; rerun to resume.")
print(f"done: {status['completed']} texts, wall {time.time() - t_start:.0f}s, peak {status['peak_temperatures_c']}")
