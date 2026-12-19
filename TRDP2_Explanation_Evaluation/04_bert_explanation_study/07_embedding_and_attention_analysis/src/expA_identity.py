"""Experiment A: tokens lose their identity with depth (forward passes only).

    <rfem python> 03_bert_embedding\\expA_identity.py sst2|agnews [--check]

For every text, token i and layer l = 0..12 (h^(0) = hidden_states[0] = embedding output after LayerNorm):
    cos_self(i, l) = cos(h_i^(l), h_i^(0))
    ident(i, l)    = 1 if argmax_j cos(h_i^(l), h_j^(0)) == i  (j over all positions of the same text)
Per text: mean over the tokens of each group (CLS, SEP, punctuation, function, content, all).
Across texts: mean and 95 % bootstrap interval (unchanged bootstrap_ci_batched, 2,000 draws), unit = text.
--check: no GPU work; loads data, tokenizer and token groups only.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()

DS = sys.argv[1]
CHECK_ONLY = '--check' in sys.argv
CFG = DATASETS[DS]
OUT = out_dir(DS)

# ---- shared code exec'd into this script's globals, as in the notebooks ----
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
assert model.config.output_hidden_states is True

ENC = [tokenizer(t)['input_ids'] for t in TEXTS.text]
TOKS = [tokenizer.convert_ids_to_tokens(ids) for ids in ENC]
LABS = [token_group_labels(t, word_groups, is_punctuation_token) for t in TOKS]
assert max(len(e) for e in ENC) <= model.config.max_position_embeddings
counts = pd.Series([l for lab in LABS for l in lab]).value_counts()
print(f'{DS}: {len(TEXTS)} texts, {sum(map(len, ENC))} tokens; groups: {counts.to_dict()}; '
      f'stopwords {sw_n} (sha {sw_sha[:12]})', flush=True)

if CHECK_ONLY:
    i = 0
    print('example:', list(zip(TOKS[i], LABS[i]))[:25])
    raise SystemExit('check only: no GPU work done')

# ---- GPU job ----
DEV = torch.device('cuda')
PARTIAL = OUT / 'A_per_text.partial.parquet'
FINAL = OUT / 'A_per_text.parquet'
STATUS = OUT / 'A_STATUS.json'
LAYERS = model.config.num_hidden_layers + 1          # 13 = embedding output + 12 layers


def per_text_rows(sid, hs, lab):
    """hs: (13, T, 768) on GPU. Returns rows (sentence_id, group, layer, n_tokens, mean_cos, ident_share)."""
    n = F.normalize(hs.double(), dim=-1)
    cos_self = (n * n[0:1]).sum(-1)                              # (13, T)
    sim = n @ n[0].transpose(0, 1)                               # (13, T, T): cos(h_i^l, h_j^0)
    ident = (sim.argmax(-1) == torch.arange(n.shape[1], device=n.device)).double()   # (13, T)
    assert torch.allclose(cos_self[0], torch.ones_like(cos_self[0]), atol=1e-6)
    assert bool(ident[0].all()), f'{sid}: layer 0 not self-identifiable'
    cos_self, ident = cos_self.cpu().numpy(), ident.cpu().numpy()
    lab = np.asarray(lab)
    rows = []
    for g in GROUPS + ['all']:
        idx = np.arange(len(lab)) if g == 'all' else np.flatnonzero(lab == g)
        if len(idx) == 0:
            continue
        for l in range(LAYERS):
            rows.append(dict(sentence_id=sid, group=g, layer=l, n_tokens=len(idx),
                             mean_cos=float(cos_self[l, idx].mean()), ident_share=float(ident[l, idx].mean())))
    return rows


done = pd.read_parquet(PARTIAL) if PARTIAL.is_file() else pd.DataFrame()
done_ids = set(done.sentence_id) if len(done) else set()
rows = [] if not len(done) else done.to_dict('records')
t0 = time.time()
stop_reason = None
with gpu_guard.GpuJob(f'03_bert_embedding/expA_identity.py {DS}'):
    watchdog = SensorLimitWatchdog(TEMP_LIMITS_C, TEMP_POLL_SECONDS, TEMP_TRIP_CONSECUTIVE, SENSOR_FAILURE_LIMIT,
                                   OUT / 'logs' / 'A_temperature_log.csv')
    watchdog.start()
    first = watchdog.read()
    if not any(first.get(k) is not None for k in ('gpu_c', 'acpi_zone_c', 'cpu_lhm_c')) and not ALLOW_RUN_WITHOUT_SENSORS:
        raise SystemExit('No temperature sensor readable; refusing to start (fail-safe).')
    model = model.to(DEV)
    try:
        for k, (sid, ids, lab) in enumerate(zip(TEXTS.sentence_id, ENC, LABS)):
            if sid in done_ids:
                continue
            if gpu_guard.thermal_stop_requested() or watchdog.tripped():
                stop_reason = watchdog.reason or 'THERMAL_STOP.flag present'
                break
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device=DEV), output_hidden_states=True)
            hs = torch.stack(out.hidden_states, 0)[:, 0]          # (13, T, 768)
            assert hs.shape[0] == LAYERS
            rows += per_text_rows(sid, hs, lab)
            if (k + 1) % 100 == 0:
                pd.DataFrame(rows).to_parquet(PARTIAL, index=False)
                print(f'{k + 1}/{len(TEXTS)}  {time.time() - t0:.0f}s  {watchdog.status_text()}', flush=True)
    finally:
        watchdog.stop()
        peak = dict(watchdog.peak)
        model = model.cpu()
        torch.cuda.empty_cache()

per_text = pd.DataFrame(rows)
if stop_reason:
    per_text.to_parquet(PARTIAL, index=False)
    json_save(STATUS, dict(state='stopped', reason=stop_reason, texts_done=int(per_text.sentence_id.nunique()),
                           peak_c=peak, utc=datetime.now(timezone.utc).isoformat()))
    raise SystemExit(f'Thermal stop: {stop_reason}. Partial results saved; rerun to resume after cooling.')

runtime = time.time() - t0
assert per_text.sentence_id.nunique() == len(TEXTS)
per_text.to_parquet(FINAL, index=False)
per_text.to_csv(OUT / 'A_per_text.csv', index=False)
if PARTIAL.is_file():
    PARTIAL.unlink()

# ---- summary over texts: mean and 95 % bootstrap interval (unit = text) ----
summ = []
for gi, g in enumerate(GROUPS + ['all']):
    for l in range(LAYERS):
        sub = per_text[(per_text.group == g) & (per_text.layer == l)]
        if not len(sub):
            continue
        lo_c, hi_c = bootstrap_ci_batched(sub.mean_cos, seed_offset=10_000 + 100 * gi + l)
        lo_i, hi_i = bootstrap_ci_batched(sub.ident_share, seed_offset=20_000 + 100 * gi + l)
        summ.append(dict(dataset=DS, group=g, layer=l, n_texts=len(sub), n_tokens=int(sub.n_tokens.sum()),
                         mean_cos=sub.mean_cos.mean(), cos_lo=lo_c, cos_hi=hi_c,
                         ident_share=sub.ident_share.mean(), ident_lo=lo_i, ident_hi=hi_i))
summary = pd.DataFrame(summ)
summary.to_csv(OUT / 'A_summary.csv', index=False)
json_save(OUT / f'run_config_A_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json',
          dict(experiment='A', dataset=DS, env=gpu_guard.env_info(), model=MODEL_NAME, model_revision=MODEL_REVISION,
               shared_code=str(SHARED), shared_code_sha256=sha256_file(SHARED), n_texts=len(TEXTS),
               stopwords_sha256=sw_sha, n_stopwords=sw_n, bootstrap_draws=BOOTSTRAP_DRAWS, seed=SEED,
               runtime_s=runtime, peak_c=peak, temp_limits_c=TEMP_LIMITS_C))
json_save(STATUS, dict(state='complete', runtime_s=runtime, peak_c=peak, utc=datetime.now(timezone.utc).isoformat()))
print(summary[summary.layer.isin([0, 1, 6, 12])].round(3).to_string(index=False))
print(f'done in {runtime:.0f}s; peak temperatures {peak}')
