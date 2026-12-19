"""Step 8: Kernel SHAP main run through the unchanged evaluation protocol (DAUC, IAUC, Delta A^F).

    <rfem python> 04_kernel_shap\\kshap_eval.py sst2|agnews          (started by RUN_STEP8_KSHAP.bat; log in final_logs)

All 872 SST-2 validation sentences / all 1,000 AG News main texts (pilot decision: budget B = 2M + 2048, no subset).
Uses the shared code's own run_split -> evaluate_sentence -> collapse_metrics and summarise_split, unchanged:
[MASK] removal, target = class predicted for the original text, 5 tie draws, 5 random-control draws, CPU-vs-GPU
probability tolerance 1e-4, checkpoints every CHUNK_SIZE = 100 rows, resume (rerun the same command), failure log.
Per-text Kernel SHAP record (word scores phi, phi_0, f(x), M, budget, exact, draws, distinct coalitions, runtime)
is saved in the map_diagnostics chunks. Additivity < 1e-5 is asserted per text inside analyse_kshap.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *                       # all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

DS, KSHAP_DEVICE = sys.argv[1], 'cuda'
assert DS in ('sst2', 'agnews')
KSHAP_SETUP = Path(__file__).resolve().parent / 'kshap_setup.py'
exec(compile(KSHAP_SETUP.read_text(encoding='utf-8'), str(KSHAP_SETUP), 'exec'), globals())
decision = json.loads((S2_DIR / 'outputs' / 'pilot' / 'pilot_decision.json').read_text(encoding='utf-8'))
assert decision['chosen_budget'] == 'default' and decision['agnews_run'] == 'all 1000', decision
assert KSHAP_BUDGET_FN is kshap_core.default_budget and CHUNK_SIZE == 100

SPLIT = 'validation' if DS == 'sst2' else 'main'          # split names the shared audit rules know
texts = load_texts(DS)
SPLIT_FRAMES = {SPLIT: texts.rename(columns={'text': 'sentence'})[['sentence_id', 'label', 'sentence']]}
RUN_ID = 'kshap_full'
OUT = S2_DIR / 'outputs' / DS
OUT.mkdir(parents=True, exist_ok=True)
if not outer_watchdog_alive():
    raise SystemExit('final_logs/watchdog_log.csv is not growing: start final_tools\\final_watchdog.py first.')

print(f'{DS}: split {SPLIT!r}, {len(texts)} texts, budget 2M + 2048, batch {KSHAP_BATCH} -> {OUT}', flush=True)
t_start = time.time()
with gpu_guard.GpuJob(f'04_kernel_shap/kshap_eval.py {DS}'):
    watchdog = start_watchdog(OUT / 'temperature_log.csv')
    scorer = copy.deepcopy(model).to(SCORE_DEVICE).eval()   # GPU copy: scores coalitions and masked inputs
    try:
        status = run_split(SPLIT, analyse_kshap, token_scores_kshap, map_diagnostics_kshap, label='Kernel SHAP')
    except ThermalStop as e:
        raise SystemExit(f'Thermal stop: {e}\nLet the laptop cool, delete THERMAL_STOP.flag if present, '
                         f'then rerun RUN_STEP8_KSHAP.bat (it resumes).')
    finally:
        watchdog.stop()
        del scorer
        torch.cuda.empty_cache()

failures = load_split(SPLIT, 'failures')
if len(failures):
    print(failures.to_string())
    raise SystemExit(f'{len(failures)} texts failed (see above). Stopping: no silent fixes.')
assert status['complete'], status
md = load_split(SPLIT, 'map_diagnostics')
md = md[md.method == 'kernel_shap']
assert md.sentence_id.nunique() == len(texts) and (md.additivity_error < ADDITIVITY_TOL).all()
assert (md.budget == 2 * md.M + 2048).all()
assert ((md.fx - md.p_original_cpu).abs() < PROB_TOLERANCE).all()
res = summarise_split(SPLIT, ['kernel_shap', 'random_control'])
json_save(OUT / f'run_config_kshap_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json',
          dict(step=8, dataset=DS, split=SPLIT, env=gpu_guard.env_info(), model=MODEL_NAME, model_revision=MODEL_REVISION,
               shared_code=str(SHARED), shared_code_sha256=sha256_file(SHARED),
               kshap_core_sha256=sha256_file(S2_DIR / 'kshap_core.py'), kshap_setup_sha256=sha256_file(KSHAP_SETUP),
               n_texts=len(texts), budget='2M + 2048', kshap_batch=KSHAP_BATCH, seed_stream=KSHAP_SEED_STREAM,
               n_exact=int(md.exact.astype(str).str.lower().eq('true').sum()), additivity_max=float(md.additivity_error.max()),
               tie_draws=TIE_DRAWS, random_control_draws=RANDOM_CONTROL_DRAWS, bootstrap_draws=BOOTSTRAP_DRAWS,
               prob_tolerance=PROB_TOLERANCE, chunk_size=CHUNK_SIZE, status=status, accuracy=res['accuracy'],
               wall_s=time.time() - t_start, temp_limits_c=TEMP_LIMITS_C))
pd.set_option('display.width', 200)
print(results_table(res['summary']).to_string())
print(f"accuracy {res['accuracy']:.4f}; wall {time.time() - t_start:.0f}s; peak {status['peak_temperatures_c']}")
print('STEP8_DONE', DS, flush=True)
