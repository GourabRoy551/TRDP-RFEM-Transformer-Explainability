"""Experiment C (GPU part): attention weight versus contribution (Kobayashi et al. 2020).

    <rfem python> 03_bert_embedding\\expC_norms.py sst2|agnews [--check]

Layer l (1..12), head h, x_j = hidden_states[l-1][j], alpha_h(i, j) = attention weight (eager, post-softmax):
    f_h(x_j) = (x_j W_V^h + b_V^h) W_O^h          (W_O^h = the 64 input columns of attention.output.dense for head h)
    n(i, j)  = || sum_h alpha_h(i, j) f_h(x_j) ||
Check (asserted, all layers, all rows, first 20 texts): sum_j sum_h alpha_h(i, j) f_h(x_j) + b_O equals the output of
attention.output.dense (before dropout and the residual LayerNorm), captured with a forward hook, within 1e-4.
Also asserted on the same 20 texts: the recomputed raw attention ([CLS] row, mean over heads, last layer) equals the
saved raw_attention scores of the report runs (within 1e-5).
Saved: norm-weighted attention = [CLS] row of n at layer 12 (token level; word score = sum over WordPieces later);
the [CLS] row of n at every layer; per token at layer 12: mean_h alpha_h(CLS, j) and mean_h ||f_h(x_j)||;
the same for the demonstration texts (S1-S10 or D1-D10).
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

DS = sys.argv[1]
CHECK_ONLY = '--check' in sys.argv
CFG = DATASETS[DS]
OUT = out_dir(DS)
N_CHECK = 20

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

TEXTS = load_texts(DS)
if DS == 'sst2':
    DEMOS = pd.DataFrame([dict(demo_id=s, sentence_id=s, text=t) for s, t, _ in source_assignment('sentences')])
else:
    DEMOS = load_demos('agnews')[['demo_id', 'sentence_id', 'text']]
SAVED_RAW = saved_scores(DS)[['sentence_id', 'position', 'token', 'raw_attention']] if not CHECK_ONLY else None

tokenizer, model = load_pretrained(local_only=True)
model.config.output_hidden_states = True
model = model.float().eval()
assert model.config.output_attentions is True and model.config._attn_implementation == 'eager'
LAYERS = model.bert.encoder.layer
H, DH = model.config.num_attention_heads, model.config.hidden_size // model.config.num_attention_heads
for L in LAYERS:
    assert L.attention.self.value.out_features == H * DH and L.attention.output.dense.in_features == H * DH
print(f'{DS}: {len(TEXTS)} texts + {len(DEMOS)} demos; {len(LAYERS)} layers x {H} heads x {DH}', flush=True)
if CHECK_ONLY:
    raise SystemExit('check only: no GPU work done')

DEV = torch.device('cuda')
captured = {}
hooks = [L.attention.output.dense.register_forward_hook(
    lambda mod, inp, out, l=l: captured.__setitem__(l, out.detach())) for l, L in enumerate(LAYERS)]


@torch.no_grad()
def analyse(ids, check):
    """One text. Returns dict of per-token arrays; if check, asserts the decomposition at every layer."""
    ii = torch.tensor([ids], device=DEV)
    captured.clear()
    out = model(input_ids=ii, output_hidden_states=True, output_attentions=True)
    res, max_err = {'n_cls_by_layer': []}, 0.0
    for l, L in enumerate(LAYERS):
        x = out.hidden_states[l][0].double()                                 # input to layer l+1, (T, 768)
        a = out.attentions[l][0].double()                                    # (H, T, T)
        T = x.shape[0]
        v = F.linear(x, L.attention.self.value.weight.double(), L.attention.self.value.bias.double())
        v = v.view(T, H, DH).transpose(0, 1)                                 # (H, T, 64)
        Wo = L.attention.output.dense.weight.double().view(-1, H, DH).permute(1, 2, 0)   # (H, 64, 768)
        f = torch.bmm(v, Wo)                                                 # (H, T, 768): f_h(x_j)
        if check:
            recon = torch.einsum('hij,hjd->id', a, f) + L.attention.output.dense.bias.double()
            err = float((recon - captured[l][0].double()).abs().max())
            assert err < 1e-4, f'layer {l + 1}: decomposition error {err:.2e}'
            max_err = max(max_err, err)
        n_cls = torch.einsum('hj,hjd->jd', a[:, 0, :], f).norm(dim=-1)      # n(CLS, j)
        res['n_cls_by_layer'].append(n_cls.cpu().numpy())
        if l == len(LAYERS) - 1:
            res['alpha_cls_mean'] = a[:, 0, :].mean(0).cpu().numpy()
            res['fnorm_mean_heads'] = f.norm(dim=-1).mean(0).cpu().numpy()
            res['raw_attention'] = out.attentions[l][0].mean(0)[0].double().cpu().numpy()   # as in analyse_sentence
    res['probs'] = out.logits.float().softmax(-1)[0].double().cpu().numpy()
    return res, max_err


tok_rows, layer_rows, demo_rows, checks = [], [], [], []
t0, stop_reason = time.time(), None
with gpu_guard.GpuJob(f'03_bert_embedding/expC_norms.py {DS}'):
    watchdog = SensorLimitWatchdog(TEMP_LIMITS_C, TEMP_POLL_SECONDS, TEMP_TRIP_CONSECUTIVE, SENSOR_FAILURE_LIMIT,
                                   OUT / 'logs' / 'C_temperature_log.csv')
    watchdog.start()
    first = watchdog.read()
    if not any(first.get(k) is not None for k in ('gpu_c', 'acpi_zone_c', 'cpu_lhm_c')) and not ALLOW_RUN_WITHOUT_SENSORS:
        raise SystemExit('No temperature sensor readable; refusing to start (fail-safe).')
    model = model.to(DEV)
    try:
        jobs = [('main', r.sentence_id, r.text, None) for r in TEXTS.itertuples()] + \
               [('demo', r.sentence_id, r.text, r.demo_id) for r in DEMOS.itertuples()]
        for k, (kind, sid, text, demo_id) in enumerate(jobs):
            if gpu_guard.thermal_stop_requested() or watchdog.tripped():
                stop_reason = watchdog.reason or 'THERMAL_STOP.flag present'
                break
            ids = tokenizer(text)['input_ids']
            toks = tokenizer.convert_ids_to_tokens(ids)
            lab = token_group_labels(toks, word_groups, is_punctuation_token)
            check = kind == 'main' and k < N_CHECK
            res, err = analyse(ids, check)
            base = dict(sentence_id=sid, position=np.arange(len(ids)), token=toks, group=lab,
                        norm_weighted=res['n_cls_by_layer'][-1], raw_attention=res['raw_attention'],
                        alpha_cls_mean=res['alpha_cls_mean'], fnorm_mean_heads=res['fnorm_mean_heads'])
            if kind == 'main':
                tok_rows.append(pd.DataFrame(base))
                layer_rows.append(pd.DataFrame(dict(sentence_id=sid, position=np.tile(np.arange(len(ids)), len(LAYERS)),
                                                    layer=np.repeat(np.arange(1, len(LAYERS) + 1), len(ids)),
                                                    n_cls=np.concatenate(res['n_cls_by_layer']))))
            else:
                demo_rows.append(pd.DataFrame(base).assign(demo_id=demo_id, text=text,
                                                           predicted_class=int(res['probs'].argmax()),
                                                           p_predicted=float(res['probs'].max())))
            if check:
                saved = SAVED_RAW[SAVED_RAW.sentence_id == sid].sort_values('position')
                assert list(saved.token) == toks, f'{sid}: token mismatch with saved scores'
                raw_err = float(np.abs(saved.raw_attention.to_numpy() - res['raw_attention']).max())
                assert raw_err < 1e-5, f'{sid}: recomputed raw attention differs from saved by {raw_err:.2e}'
                checks.append(dict(sentence_id=sid, decomposition_max_abs_err=err, raw_attention_max_abs_err=raw_err))
            if (k + 1) % 250 == 0:
                print(f'{k + 1}/{len(jobs)}  {time.time() - t0:.0f}s  {watchdog.status_text()}', flush=True)
    finally:
        watchdog.stop()
        peak = dict(watchdog.peak)
        for h_ in hooks:
            h_.remove()
        model = model.cpu()
        torch.cuda.empty_cache()

if stop_reason:   # short job (about 1 min): no partial checkpoint, simply rerun after cooling
    json_save(OUT / 'C_STATUS.json', dict(state='stopped', reason=stop_reason, peak_c=peak,
                                          utc=datetime.now(timezone.utc).isoformat()))
    raise SystemExit(f'Thermal stop: {stop_reason}. Nothing kept; rerun after cooling.')

runtime = time.time() - t0
tok = pd.concat(tok_rows, ignore_index=True)
assert tok.sentence_id.nunique() == len(TEXTS)
checks = pd.DataFrame(checks)
assert len(checks) == N_CHECK
tok.to_parquet(OUT / 'C_token_scores.parquet', index=False)
pd.concat(layer_rows, ignore_index=True).to_parquet(OUT / 'C_norm_weighted_by_layer.parquet', index=False)
pd.concat(demo_rows, ignore_index=True).to_parquet(OUT / 'C_demo_token_scores.parquet', index=False)
checks.to_csv(OUT / 'C_checks_20_texts.csv', index=False)
summary = dict(state='complete', runtime_s=runtime, peak_c=peak, n_texts=len(TEXTS), n_demos=len(DEMOS),
               decomposition_check=dict(n_texts=N_CHECK, layers='1-12', tolerance=1e-4,
                                        max_abs_err=float(checks.decomposition_max_abs_err.max())),
               raw_attention_check=dict(n_texts=N_CHECK, tolerance=1e-5,
                                        max_abs_err=float(checks.raw_attention_max_abs_err.max())),
               utc=datetime.now(timezone.utc).isoformat())
json_save(OUT / 'C_STATUS.json', summary)
json_save(OUT / f'run_config_C_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json',
          dict(experiment='C', dataset=DS, env=gpu_guard.env_info(), model=MODEL_NAME, model_revision=MODEL_REVISION,
               shared_code_sha256=sha256_file(SHARED), saved_score_sources=SAVED_RUNS[DS], **summary,
               temp_limits_c=TEMP_LIMITS_C))
print(json.dumps(summary, indent=1))
