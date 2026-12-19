"""Experiment D pilot checks (no GPU work).

    <rfem python> 03_bert_embedding\\checkD_pilot.py
1. CPU-vs-GPU probability gap < 1e-4 for every scored order (evaluate_sentence asserts it; re-checked here).
2. Decoded masked inputs for 2 texts per dataset (printed, saved to D_pilot/decoded_inputs_2_texts.csv).
3. Norm-weighted token scores (CPU, Step 4) equal the Step 3 GPU scores (C_token_scores) within rtol 1e-4.
4. The protocol is unchanged: per-text Delta A^F, DAUC and IAUC of the controls that do not depend on the
   explanation (random_control, position orders) equal the saved report runs within 1e-4.
5. Runtime estimate for the full run.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

PARTNER = {'sst2': SST2_ROOT / 'comparison' / 'outputs' / 'comparison_20261019T130547_262107Z' / 'validation',
           'agnews': SAVED_RUNS['agnews']['ours']}
SPLIT = {'sst2': 'validation', 'agnews': 'pilot'}
report = {}
for ds in ['sst2', 'agnews']:
    d = out_dir(ds) / 'D_pilot' / SPLIT[ds] / 'chunks'
    rd = lambda kind: pd.concat([pd.read_parquet(f) for f in sorted(d.glob(f'{kind}_*.parquet'))], ignore_index=True)
    mall, per, pert, ts, tim = rd('metrics_all_orders'), rd('per_sentence'), rd('perturbations'), rd('token_scores'), rd('timing')
    assert per.sentence_id.nunique() == 20 and not list(d.glob('failures_*.parquet'))
    gap = float(mall.cpu_scorer_gap.max())
    assert gap < 1e-4, gap

    ids = per.sentence_id.unique()[:2]
    show = pert[pert.sentence_id.isin(ids)].sort_values(['sentence_id', 'n_masked_groups', 'seq_id'])
    show = show.groupby('sentence_id').apply(lambda f: f.iloc[[0, 1, 2, len(f) // 2, -1]], include_groups=False)
    show = show.reset_index(level=0)[['sentence_id', 'n_masked_groups', 'masked_words', 'decoded_input', 'p_target']]
    show.to_csv(out_dir(ds) / 'D_pilot' / 'decoded_inputs_2_texts.csv', index=False)

    c = pd.read_parquet(out_dir(ds) / 'C_token_scores.parquet')[['sentence_id', 'position', 'token', 'norm_weighted']]
    m = ts.merge(c, on=['sentence_id', 'position'], suffixes=('', '_C'), validate='one_to_one')
    assert len(m) == len(ts) and (m.token == m.token_C).all()
    rel = float((np.abs(m.norm_weighted - m.norm_weighted_C) / np.abs(m.norm_weighted_C).clip(1e-12)).max())
    assert np.allclose(m.norm_weighted, m.norm_weighted_C, rtol=1e-4, atol=1e-6), rel

    saved = pd.concat([pd.read_parquet(f) for f in sorted((PARTNER[ds] / 'chunks').glob('per_sentence_*.parquet'))])
    ctrl = ['random_control', 'position_left_to_right', 'position_right_to_left']
    a = per[per.method.isin(ctrl)].merge(saved[saved.method.isin(ctrl)], on=['sentence_id', 'method'], suffixes=('', '_s'))
    assert len(a) == 20 * len(ctrl), len(a)
    ctrl_err = float(max((a[k] - a[f'{k}_s']).abs().max() for k in ['delta_af', 'dauc', 'iauc']))
    assert ctrl_err < 1e-4, ctrl_err

    n_full = DATASETS[ds]['n_texts']
    sec = tim.row_wall_s.astype(float)
    full_texts = load_texts(ds)
    # scale by WordPiece length: runtime grows with the number of words, and the pilot rows are the first 20
    est = float(sec.mean() * n_full)
    report[ds] = dict(max_cpu_scorer_gap=gap, nw_cpu_vs_gpu_max_rel_diff=rel, control_metrics_max_abs_diff=ctrl_err,
                      pilot_mean_s_per_text=float(sec.mean()), pilot_median_s_per_text=float(sec.median()),
                      full_estimate_min=est / 60, n_full=n_full)
    print(f'===== {ds}: decoded masked inputs (2 texts; original, 1 word, 2 words, middle, all masked) =====')
    pd.set_option('display.max_colwidth', 120); pd.set_option('display.width', 250)
    print(show.to_string(index=False))
(AGN / '03_bert_embedding' / 'outputs' / 'D_pilot_checks.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
print(json.dumps(report, indent=1))
