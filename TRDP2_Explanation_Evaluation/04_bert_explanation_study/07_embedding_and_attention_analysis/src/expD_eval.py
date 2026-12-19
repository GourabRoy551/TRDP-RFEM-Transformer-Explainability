"""Experiment D: norm-weighted attention through the unchanged evaluation protocol (DAUC, IAUC, Delta A^F).

    <rfem python> 03_bert_embedding\\expD_eval.py sst2|agnews pilot|full

Uses the shared code's own run_split -> evaluate_sentence -> collapse_metrics and summarise_split, unchanged:
[MASK] removal, target = class predicted for the original text, 5 tie draws, 5 random-control draws, CPU-vs-GPU
probability tolerance 1e-4, checkpoints every CHUNK_SIZE rows, resume, failure log.
Only the explanation is new: norm-weighted attention = [CLS] row of n(i, j) = || sum_h alpha_h(i, j) f_h(x_j) || at
layer 12, computed from the CPU model's forward pass (the same pass that gives the original-text probabilities).
Adapter functions (the notebooks define these per method too): explanation_token_scores, explanation_runtime,
token-score and map-diagnostic frames.
pilot = first 20 texts (separate folder, never in results); full = all 872 / 1,000 texts.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

DS, MODE = sys.argv[1], sys.argv[2]
assert MODE in ('pilot', 'full')
CFG = DATASETS[DS]
N_PILOT = 20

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
SCORE_DEVICE = torch.device('cuda')

SPLIT = 'validation' if DS == 'sst2' else ('main' if MODE == 'full' else 'pilot')   # names the audit rules know
texts = load_texts(DS)
if MODE == 'pilot':
    texts = texts.head(N_PILOT)
SPLIT_FRAMES = {SPLIT: texts.rename(columns={'text': 'sentence'})[['sentence_id', 'label', 'sentence']]}
RUN_ID = f'D_{MODE}'
OUT = out_dir(DS) / RUN_ID
OUT.mkdir(parents=True, exist_ok=True)

tokenizer, model = load_pretrained(local_only=True)
model.config.output_hidden_states = True
model = model.cpu().float().eval()                       # CPU model: tokens, attentions, values, predicted class
assert model.config.output_attentions is True and model.config._attn_implementation == 'eager'
MASK_ID = tokenizer.mask_token_id
LAST = model.bert.encoder.layer[-1]
H = model.config.num_attention_heads
DH = model.config.hidden_size // H
METHOD_LABELS = dict(METHOD_LABELS, norm_weighted='Norm-weighted attention')


@torch.no_grad()
def norm_weighted_cls(out):
    x = out.hidden_states[-2][0].double()                                  # input to layer 12
    a = out.attentions[-1][0].double()                                     # (H, T, T)
    T = x.shape[0]
    v = F.linear(x, LAST.attention.self.value.weight.double(), LAST.attention.self.value.bias.double())
    f = torch.bmm(v.view(T, H, DH).transpose(0, 1),
                  LAST.attention.output.dense.weight.double().view(-1, H, DH).permute(1, 2, 0))   # (H, T, 768)
    return torch.einsum('hj,hjd->jd', a[:, 0, :], f).norm(dim=-1)


@torch.no_grad()
def analyse_nw(sid, text, label=None):
    inputs = tokenizer(text, return_tensors='pt')
    if inputs['input_ids'].shape[1] > model.config.max_position_embeddings:
        raise ValueError(f'{sid}: exceeds the 512-token limit; not truncated.')
    t0 = time.perf_counter()
    out = model(**inputs, output_hidden_states=True)
    forward_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    nw = norm_weighted_cls(out)
    nw_s = time.perf_counter() - t0
    probs = out.logits.softmax(-1)[0].detach()
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    return dict(sid=sid, text=text, label=label, tokens=tokens, input_ids=inputs['input_ids'][0], probabilities=probs,
                prediction=int(probs.argmax()), nw_cls=nw, timing=dict(forward_s=forward_s, norm_weighted_readout_s=nw_s))


def explanation_token_scores(r):                     # read by the unchanged evaluate_sentence
    return {'norm_weighted': r['nw_cls']}


def explanation_runtime(timing):                     # runtime bookkeeping only (replaces the RFEM-specific version)
    return {'norm_weighted': timing['forward_s'] + timing['norm_weighted_readout_s']}


def token_scores_nw(r):
    return pd.DataFrame({'position': range(len(r['tokens'])), 'token': r['tokens'], 'norm_weighted': r['nw_cls'].numpy()})


def map_diagnostics_nw(r):
    u = group_scores(r['nw_cls'], word_groups(r['tokens']))
    return [dict(sentence_id=r['sid'], method='norm_weighted', **map_diagnostics(u))]


class GuardedWatchdog(SensorLimitWatchdog):
    """The shared inner watchdog, plus the outer watchdog's THERMAL_STOP.flag (checked by run_split between rows)."""
    def tripped(self):
        if gpu_guard.thermal_stop_requested() and not self.stop_event.is_set():
            self.reason = 'THERMAL_STOP.flag written by the outer watchdog'
            self.stop_event.set()
        return super().tripped()


print(f'{DS} {MODE}: split {SPLIT!r}, {len(texts)} texts -> {OUT}', flush=True)
t_start = time.time()
with gpu_guard.GpuJob(f'03_bert_embedding/expD_eval.py {DS} {MODE}'):
    watchdog = GuardedWatchdog(TEMP_LIMITS_C, TEMP_POLL_SECONDS, TEMP_TRIP_CONSECUTIVE, SENSOR_FAILURE_LIMIT,
                               OUT / 'temperature_log.csv')
    watchdog.start()
    first = watchdog.read()
    if not any(first.get(k) is not None for k in ('gpu_c', 'acpi_zone_c', 'cpu_lhm_c')) and not ALLOW_RUN_WITHOUT_SENSORS:
        raise SystemExit('No temperature sensor readable; refusing to start (fail-safe).')
    scorer = copy.deepcopy(model).to(SCORE_DEVICE).eval()   # GPU copy: scores the masked inputs
    try:
        status = run_split(SPLIT, analyse_nw, token_scores_nw, map_diagnostics_nw, label='Norm-weighted')
    except ThermalStop as e:
        raise SystemExit(f'Thermal stop: {e}')
    finally:
        watchdog.stop()
        del scorer
        torch.cuda.empty_cache()

failures = load_split(SPLIT, 'failures')
if len(failures):
    print(failures.to_string())
    raise SystemExit(f'{len(failures)} texts failed (see above). Stopping: no silent fixes.')
assert status['complete'], status
res = summarise_split(SPLIT, ['norm_weighted', 'random_control'])
json_save(OUT / f'run_config_D_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json',
          dict(experiment='D', dataset=DS, mode=MODE, split=SPLIT, env=gpu_guard.env_info(), model=MODEL_NAME,
               model_revision=MODEL_REVISION, shared_code=str(SHARED), shared_code_sha256=sha256_file(SHARED),
               n_texts=len(texts), tie_draws=TIE_DRAWS, random_control_draws=RANDOM_CONTROL_DRAWS,
               bootstrap_draws=BOOTSTRAP_DRAWS, prob_tolerance=PROB_TOLERANCE, chunk_size=CHUNK_SIZE,
               status=status, accuracy=res['accuracy'], wall_s=time.time() - t_start, temp_limits_c=TEMP_LIMITS_C))
pd.set_option('display.width', 200)
print(results_table(res['summary']).to_string())
print(f"accuracy {res['accuracy']:.4f}; wall {time.time() - t_start:.0f}s; peak {status['peak_temperatures_c']}")
