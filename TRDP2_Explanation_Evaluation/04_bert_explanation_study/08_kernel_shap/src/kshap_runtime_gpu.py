"""Step 9 helper: GPU forward-pass time on 50 texts (the cost every attention-based method shares).

    <rfem python> 04_kernel_shap\\kshap_runtime_gpu.py sst2|agnews

Why: the saved runtimes of raw attention, rollout, our RFEM and norm-weighted attention are a CPU forward pass + a
readout, while Meghna's RFEM was timed with its own GPU forward pass and Kernel SHAP scores its coalitions on the GPU.
To put every method on the same GPU, we time the forward pass that all attention methods need (eager attention,
output_attentions and output_hidden_states, batch 1) on the first 50 frozen texts after 5 warm-up texts. Method
runtimes are then assembled in kshap_combined.py as  GPU forward (median) + the method's saved readout (median).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
from s1_common import *
ENV = gpu_guard.assert_rfem_env()

DS, KSHAP_DEVICE = sys.argv[1], 'cuda'
KSHAP_SETUP = Path(__file__).resolve().parent / 'kshap_setup.py'
exec(compile(KSHAP_SETUP.read_text(encoding='utf-8'), str(KSHAP_SETUP), 'exec'), globals())
OUT = S2_DIR / 'outputs' / 'runtime_gpu'
OUT.mkdir(parents=True, exist_ok=True)
if not outer_watchdog_alive():
    raise SystemExit('final_logs/watchdog_log.csv is not growing: start final_tools\\final_watchdog.py first.')
texts = load_texts(DS).head(55)
rows = []
with gpu_guard.GpuJob(f'04_kernel_shap/kshap_runtime_gpu.py {DS}'):
    watchdog = start_watchdog(OUT / f'temperature_log_{DS}.csv')
    gm = copy.deepcopy(model).to(SCORE_DEVICE).eval()
    try:
        with torch.no_grad():
            for k, row in enumerate(texts.itertuples(index=False)):
                if watchdog.tripped():
                    raise SystemExit(f'thermal stop: {watchdog.reason}')
                inputs = {n: v.to(SCORE_DEVICE) for n, v in tokenizer(row.text, return_tensors='pt').items()}
                torch.cuda.synchronize(); t0 = time.perf_counter()
                out = gm(**inputs, output_attentions=True, output_hidden_states=True)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                assert len(out.attentions) == 12
                if k >= 5:                                         # first 5 texts are warm-up
                    rows.append(dict(dataset=DS, sentence_id=row.sentence_id, n_tokens=inputs['input_ids'].shape[1],
                                     gpu_forward_s=dt))
    finally:
        watchdog.stop()
        del gm
        torch.cuda.empty_cache()
r = pd.DataFrame(rows)
assert len(r) == 50
r.to_csv(OUT / f'{DS}_gpu_forward_50.csv', index=False)
json_save(OUT / f'{DS}_run_config.json', dict(env=ENV, n=50, warmup=5, median_s=float(r.gpu_forward_s.median()),
                                            peak=dict(watchdog.peak)))
print(f'{DS}: GPU forward median {r.gpu_forward_s.median() * 1000:.1f} ms over 50 texts; peak {watchdog.peak}')
