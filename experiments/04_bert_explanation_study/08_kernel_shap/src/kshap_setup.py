"""Session 2 setup block. exec'd into a script's globals (as the notebooks exec the shared code), never imported:

    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_bert_embedding'))
    from s1_common import *                       # all libraries first (WinError 6714 otherwise)
    ENV = gpu_guard.assert_rfem_env()
    DS, KSHAP_DEVICE = 'sst2' | 'agnews', 'cpu' | 'cuda'
    exec(compile(KSHAP_SETUP.read_text(encoding='utf-8'), str(KSHAP_SETUP), 'exec'), globals())

It execs the dataset's unchanged shared code (word_groups, masked_input_ids, score_inputs, sentence_seed,
evaluate_sentence, run_split, ...), runs the same integrity checks as 03_bert_embedding/expD_eval.py, loads the
pinned model on the CPU, and defines the Kernel SHAP explanation for the unchanged evaluate_sentence:
    analyse_kshap, explanation_token_scores, explanation_runtime, token_scores_kshap, map_diagnostics_kshap.
The script itself sets `scorer` (CPU model for the CPU test; a GPU copy inside gpu_guard.GpuJob for GPU runs).
"""
S2_DIR = AGN / '04_kernel_shap'
if str(S2_DIR) not in sys.path:
    sys.path.insert(0, str(S2_DIR))
import kshap_core

CFG = DATASETS[DS]
SHARED = CFG['shared']
exec(compile(SHARED.read_text(encoding='utf-8'), str(SHARED), 'exec'), globals())
assert MODEL_NAME == CFG['model'] and MODEL_REVISION == CFG['revision'], (MODEL_NAME, MODEL_REVISION)
assert sha256_file(CFG['source']) == EXPECTED_SOURCE_SHA256, 'preserved TRDP1 source changed'
assert (TIE_DRAWS, RANDOM_CONTROL_DRAWS, BOOTSTRAP_DRAWS, PROB_TOLERANCE) == (5, 5, 2000, 1e-4)
source_tree = ast.parse(CFG['source'].read_text(encoding='utf-8-sig'))
SPECIAL_TOKENS, PUNCT_SET = source_assignment('SPECIAL_TOKENS'), source_assignment('PUNCT_SET')

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.set_float32_matmul_precision('highest')
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
SCORE_DEVICE = torch.device(KSHAP_DEVICE)

CHUNK_SIZE = 100                 # Session 2 rule (checkpoint every 100 texts); shared default is 200
KSHAP_BATCH = 256                # coalitions per scorer batch (lower if VRAM requires); evaluation keeps SCORE_BATCH_SIZE
KSHAP_SEED_STREAM = 3            # sentence-seed streams: 1 = tie draws, 2 = random control (evaluate_sentence), 3 = SHAP
ADDITIVITY_TOL = 1e-5
KSHAP_BUDGET_FN = kshap_core.default_budget     # B = 2M + 2048 unless the pilot decides otherwise

tokenizer, model = load_pretrained(local_only=True)
model = model.cpu().float().eval()                       # CPU model: tokens and the original-text prediction
assert model.config.output_attentions is True and model.config._attn_implementation == 'eager'
MASK_ID = tokenizer.mask_token_id
METHOD_LABELS = dict(METHOD_LABELS, kernel_shap='Kernel SHAP')


class GuardedWatchdog(SensorLimitWatchdog):
    """The shared inner watchdog (unchanged limits), plus the outer watchdog's THERMAL_STOP.flag (as expD_eval.py)."""
    def tripped(self):
        if gpu_guard.thermal_stop_requested() and not self.stop_event.is_set():
            self.reason = 'THERMAL_STOP.flag written by the outer watchdog'
            self.stop_event.set()
        return super().tripped()


def start_watchdog(log_path):
    wd = GuardedWatchdog(TEMP_LIMITS_C, TEMP_POLL_SECONDS, TEMP_TRIP_CONSECUTIVE, SENSOR_FAILURE_LIMIT, log_path)
    wd.start()
    first = wd.read()
    if not any(first.get(k) is not None for k in ('gpu_c', 'acpi_zone_c', 'cpu_lhm_c')) and not ALLOW_RUN_WITHOUT_SENSORS:
        wd.stop()
        raise SystemExit('No temperature sensor readable; refusing to start (fail-safe).')
    return wd


def outer_watchdog_alive(max_age_s=120):
    """The outer watchdog appends to final_logs/watchdog_log.csv every few seconds."""
    p = AGN / 'final_logs' / 'watchdog_log.csv'
    return p.is_file() and time.time() - p.stat().st_mtime < max_age_s


def score_coalition_inputs(id_list):
    """The evaluation's own score_inputs, run with a larger batch; SCORE_BATCH_SIZE is restored afterwards."""
    global SCORE_BATCH_SIZE
    keep, SCORE_BATCH_SIZE = SCORE_BATCH_SIZE, KSHAP_BATCH
    try:
        return score_inputs(id_list)
    finally:
        SCORE_BATCH_SIZE = keep


@torch.no_grad()
def analyse_kshap(sid, text, label=None, budget=None, seed_rep=0, mode='auto'):
    inputs = tokenizer(text, return_tensors='pt')
    if inputs['input_ids'].shape[1] > model.config.max_position_embeddings:
        raise ValueError(f'{sid}: exceeds the 512-token limit; not truncated.')
    t0 = time.perf_counter()
    out = model(**inputs)
    forward_s = time.perf_counter() - t0
    probs = out.logits.softmax(-1)[0].detach()
    c = int(probs.argmax())                                       # class predicted for the original text
    ids = inputs['input_ids'][0]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    groups = word_groups(tokens)                                  # players
    M = len(groups)
    B = KSHAP_BUDGET_FN(M) if budget is None else int(budget)
    rng = np.random.default_rng([SEED, sentence_seed(sid), KSHAP_SEED_STREAM, seed_rep])

    def value_fn(Z):                                              # f(h_x(z)) for every coalition row z
        id_list = [masked_input_ids(ids, groups, frozenset(np.flatnonzero(z == 0).tolist())) for z in Z]
        return score_coalition_inputs(id_list)[:, c]

    sync_device(); t0 = time.perf_counter()
    ks = kshap_core.kernel_shap(M, value_fn, B, rng, mode=mode)
    sync_device(); kshap_s = time.perf_counter() - t0
    assert ks['additivity_error'] < ADDITIVITY_TOL, f"{sid}: additivity error {ks['additivity_error']:.2e}"
    tok = torch.zeros(len(tokens), dtype=torch.float64)          # word score on its first WordPiece, 0 on the rest:
    for w, g in enumerate(groups):                                # group_scores() sums them back to exactly phi_w
        tok[g['positions'][0]] = float(ks['phi'][w])
    return dict(sid=sid, text=text, label=label, tokens=tokens, input_ids=ids, probabilities=probs, prediction=c,
                groups=groups, kshap=ks, kshap_tok=tok, timing=dict(forward_s=forward_s, kernel_shap_s=kshap_s))


def explanation_token_scores(r):                     # read by the unchanged evaluate_sentence
    return {'kernel_shap': r['kshap_tok']}


def explanation_runtime(timing):                     # runtime bookkeeping only
    return {'kernel_shap': timing['forward_s'] + timing['kernel_shap_s']}


def token_scores_kshap(r):
    return pd.DataFrame({'position': range(len(r['tokens'])), 'token': r['tokens'], 'kernel_shap': r['kshap_tok'].numpy()})


def map_diagnostics_kshap(r):
    """Map diagnostics + every per-text Kernel SHAP quantity (word scores, phi_0, f(x), M, budget, exact, runtime)."""
    ks = r['kshap']
    u = group_scores(r['kshap_tok'], r['groups'])
    assert np.array_equal(u, ks['phi']), 'token -> word score round trip changed phi'
    return [dict(sentence_id=r['sid'], method='kernel_shap', **map_diagnostics(u),
                 words=' | '.join(g['word'] for g in r['groups']), phi=' '.join(f'{x:.17g}' for x in ks['phi']),
                 phi0=ks['phi0'], fx=ks['fx'], p_original_cpu=float(r['probabilities'][r['prediction']]),
                 target_class=r['prediction'], M=ks['M'], budget=ks['budget'], exact=ks['exact'],
                 n_draws=ks['n_draws'], n_unique=ks['n_unique'], n_model_calls=ks['n_model_calls'], rank=ks['rank'],
                 additivity_error=ks['additivity_error'], kernel_shap_s=r['timing']['kernel_shap_s'],
                 forward_s=r['timing']['forward_s'])]
