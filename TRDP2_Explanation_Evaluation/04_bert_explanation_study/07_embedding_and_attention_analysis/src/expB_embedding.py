"""Experiment B: what goes into the input vector.

    <rfem python> 03_bert_embedding\\expB_embedding.py sst2|agnews [--check]

For token i with WordPiece id x_i (single-segment input, segment 0):
    t_i = E_tok[x_i],  p_i = E_pos[i],  s_i = E_seg[0],  x_i = t_i + p_i + s_i
    e_i = LN(x_i) = gamma * (x_i - mean(x_i)) / sqrt(var(x_i) + eps) + beta     (= hidden_states[0][i] in eval mode)
Per token: ||t||, ||p||, ||s||; cos(x, t), cos(x, p), cos(x, s); cos(e, LN(t)) (same gamma, beta, eps).
Check: max |LN(t + p + s) - hidden_states[0]| < 1e-5 for every token (asserted).
Per text: mean over the tokens of each group; across texts: mean and 95 % bootstrap interval (unit = text).
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

DS = sys.argv[1]
CHECK_ONLY = '--check' in sys.argv
CFG = DATASETS[DS]
OUT = out_dir(DS)

SHARED = CFG['shared']
exec(compile(SHARED.read_text(encoding='utf-8'), str(SHARED), 'exec'), globals())
assert MODEL_NAME == CFG['model'] and MODEL_REVISION == CFG['revision'], (MODEL_NAME, MODEL_REVISION)
assert sha256_file(CFG['source']) == EXPECTED_SOURCE_SHA256, 'preserved TRDP1 source changed'
source_tree = ast.parse(CFG['source'].read_text(encoding='utf-8-sig'))
SPECIAL_TOKENS, PUNCT_SET = source_assignment('SPECIAL_TOKENS'), source_assignment('PUNCT_SET')

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.set_float32_matmul_precision('highest')
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

sw_sha, sw_n = freeze_stopwords()
TEXTS = load_texts(DS)
tokenizer, model = load_pretrained(local_only=True)
model.config.output_hidden_states = True
model = model.float().eval()
assert model.config.output_attentions is True and model.config._attn_implementation == 'eager'
assert getattr(model.config, 'position_embedding_type', 'absolute') == 'absolute'
EMB = model.bert.embeddings
LN_EPS = EMB.LayerNorm.eps

ENC = [tokenizer(t)['input_ids'] for t in TEXTS.text]
TOKS = [tokenizer.convert_ids_to_tokens(ids) for ids in ENC]
LABS = [token_group_labels(t, word_groups, is_punctuation_token) for t in TOKS]
print(f'{DS}: {len(TEXTS)} texts, {sum(map(len, ENC))} tokens; LayerNorm eps {LN_EPS}', flush=True)
if CHECK_ONLY:
    raise SystemExit('check only: no GPU work done')

DEV = torch.device('cuda')
STATUS = OUT / 'B_STATUS.json'


def cos(a, b):
    return F.cosine_similarity(a.double(), b.double(), dim=-1)


def ln(v):
    return F.layer_norm(v, EMB.LayerNorm.normalized_shape, EMB.LayerNorm.weight, EMB.LayerNorm.bias, LN_EPS)


rows, max_err = [], 0.0
t0, stop_reason = time.time(), None
with gpu_guard.GpuJob(f'03_bert_embedding/expB_embedding.py {DS}'):
    watchdog = SensorLimitWatchdog(TEMP_LIMITS_C, TEMP_POLL_SECONDS, TEMP_TRIP_CONSECUTIVE, SENSOR_FAILURE_LIMIT,
                                   OUT / 'logs' / 'B_temperature_log.csv')
    watchdog.start()
    first = watchdog.read()
    if not any(first.get(k) is not None for k in ('gpu_c', 'acpi_zone_c', 'cpu_lhm_c')) and not ALLOW_RUN_WITHOUT_SENSORS:
        raise SystemExit('No temperature sensor readable; refusing to start (fail-safe).')
    model = model.to(DEV)
    try:
        for k, (sid, ids, toks, lab) in enumerate(zip(TEXTS.sentence_id, ENC, TOKS, LABS)):
            if gpu_guard.thermal_stop_requested() or watchdog.tripped():
                stop_reason = watchdog.reason or 'THERMAL_STOP.flag present'
                break
            ii = torch.tensor([ids], device=DEV)
            T = ii.shape[1]
            with torch.no_grad():
                e = model(input_ids=ii, output_hidden_states=True).hidden_states[0][0]       # (T, 768)
                t = EMB.word_embeddings.weight[ii[0]]
                p = EMB.position_embeddings.weight[:T]
                s = EMB.token_type_embeddings.weight[0].expand(T, -1)
                x = (t + s) + p                                                            # same order as BertEmbeddings
                err = float((ln(x) - e).abs().max())
                assert err < 1e-5, f'{sid}: LN(t+p+s) differs from hidden_states[0] by {err:.2e}'
                max_err = max(max_err, err)
                vals = dict(t_norm=t.double().norm(dim=-1), p_norm=p.double().norm(dim=-1), s_norm=s.double().norm(dim=-1),
                            cos_x_t=cos(x, t), cos_x_p=cos(x, p), cos_x_s=cos(x, s), cos_e_LNt=cos(e, ln(t)))
                vals = {kk: v.cpu().numpy() for kk, v in vals.items()}
            for i in range(T):
                rows.append(dict(sentence_id=sid, pos=i, token=toks[i], group=lab[i], **{kk: float(v[i]) for kk, v in vals.items()}))
            if (k + 1) % 200 == 0:
                print(f'{k + 1}/{len(TEXTS)}  {time.time() - t0:.0f}s  max LN err {max_err:.1e}  {watchdog.status_text()}', flush=True)
    finally:
        watchdog.stop()
        peak = dict(watchdog.peak)
        model = model.cpu()
        torch.cuda.empty_cache()

if stop_reason:   # short job (< 1 min): no partial checkpoint, simply rerun after cooling
    json_save(STATUS, dict(state='stopped', reason=stop_reason, peak_c=peak, utc=datetime.now(timezone.utc).isoformat()))
    raise SystemExit(f'Thermal stop: {stop_reason}. Nothing kept; rerun after cooling.')

runtime = time.time() - t0
tok = pd.DataFrame(rows)
assert tok.sentence_id.nunique() == len(TEXTS) and len(tok) == sum(map(len, ENC))
assert np.allclose(tok.s_norm, tok.s_norm.iloc[0])                         # one segment vector for every token
tok.to_parquet(OUT / 'B_per_token.parquet', index=False)

MEASURES = ['t_norm', 'p_norm', 's_norm', 'cos_x_t', 'cos_x_p', 'cos_x_s', 'cos_e_LNt']
per_text = tok.groupby(['sentence_id', 'group'])[MEASURES].mean().reset_index()
per_text_all = tok.groupby('sentence_id')[MEASURES].mean().reset_index().assign(group='all')
per_text = pd.concat([per_text, per_text_all], ignore_index=True)
per_text.to_csv(OUT / 'B_per_text.csv', index=False)
summ = []
for gi, g in enumerate(GROUPS + ['all']):
    sub = per_text[per_text.group == g]
    for mi, m in enumerate(MEASURES):
        lo, hi = bootstrap_ci_batched(sub[m], seed_offset=30_000 + 100 * gi + mi)
        summ.append(dict(dataset=DS, group=g, measure=m, n_texts=len(sub), n_tokens=int((tok.group == g).sum()) if g != 'all' else len(tok),
                         mean=sub[m].mean(), lo=lo, hi=hi))
summary = pd.DataFrame(summ)
summary.to_csv(OUT / 'B_summary.csv', index=False)
json_save(OUT / f'run_config_B_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json',
          dict(experiment='B', dataset=DS, env=gpu_guard.env_info(), model=MODEL_NAME, model_revision=MODEL_REVISION,
               shared_code_sha256=sha256_file(SHARED), n_texts=len(TEXTS), n_tokens=len(tok), ln_eps=LN_EPS,
               ln_check_max_abs_err=max_err, ln_check_tolerance=1e-5, bootstrap_draws=BOOTSTRAP_DRAWS, seed=SEED,
               runtime_s=runtime, peak_c=peak, temp_limits_c=TEMP_LIMITS_C, stopwords_sha256=sw_sha))
json_save(STATUS, dict(state='complete', runtime_s=runtime, peak_c=peak, ln_check_max_abs_err=max_err,
                       utc=datetime.now(timezone.utc).isoformat()))
print(summary.pivot_table(index='group', columns='measure', values='mean').round(3).to_string())
print(f'LN check: max |LN(t+p+s) - hidden_states[0]| = {max_err:.2e} (< 1e-5) over {len(tok)} tokens')
print(f'done in {runtime:.0f}s; peak temperatures {peak}')
