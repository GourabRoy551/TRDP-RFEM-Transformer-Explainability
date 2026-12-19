"""Experiment C (analysis, no GPU work): function-word share of the top 3 words and frequency correlation.

    <rfem python> 03_bert_embedding\\anaC_function_words.py

Methods: our RFEM (K = 0), Meghna's RFEM, standard rollout, raw attention (saved per-token scores of the report runs)
and norm-weighted attention (C_token_scores.parquet). Word = word_groups() unit; word score = group_scores() = sum
over its WordPieces (unchanged functions).
- Function-word share: share of the top-k words (k = min(3, n_words)) that are in the frozen stopword list. The order
  is rank_groups(); for maps that are not strictly ordered (map_diagnostics status != 'strict') the share is averaged
  over the same 5 random tie orders the evaluation protocol uses (evaluate_sentence: rng [SEED, sentence_seed, 1]).
  Chance = share of stopwords among all words of the text (expected share for a random order).
- Frequency correlation: Spearman between word score and log(1 + train frequency); frequency counted with the BERT
  BasicTokenizer (lower-cased) on the dataset's train split. Texts with < 3 words or constant scores are skipped.
Unit = text; mean and 95 % bootstrap interval (unchanged bootstrap_ci_batched).
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
ENV = gpu_guard.assert_rfem_env()
from collections import Counter
from transformers.models.bert.tokenization_bert_legacy import BasicTokenizer

METHODS = ['rfem_K0.0', 'meghna_rfem', 'attention_rollout', 'raw_attention', 'norm_weighted']
TRAIN = {'sst2': (SST2_ROOT / 'shared_data' / 'sst2' / 'data' / 'train-00000-of-00001.parquet', 'sentence', 67349),
         'agnews': (None, 'text', 120000)}


def train_frequencies(ds, out):
    path = out / 'C_train_word_freq.csv'
    if path.is_file():
        f = pd.read_csv(path, keep_default_na=False)
        return dict(zip(f.word, f['count']))
    src, col, n = TRAIN[ds]
    if src is None:
        src = sorted((AGN / 'shared_data' / 'ag_news' / 'data').glob('train-*.parquet'))
        assert len(src) == 1, src
        src = src[0]
    frame = pd.read_parquet(src)
    assert len(frame) == n, (ds, len(frame))
    bt = BasicTokenizer(do_lower_case=True)
    cnt = Counter()
    for t in frame[col]:
        cnt.update(bt.tokenize(t))
    pd.DataFrame(sorted(cnt.items(), key=lambda kv: -kv[1]), columns=['word', 'count']).to_csv(path, index=False)
    return dict(cnt)


all_summ, all_text = [], []
for ds in ['sst2', 'agnews']:
    SHARED = DATASETS[ds]['shared']
    exec(compile(SHARED.read_text(encoding='utf-8'), str(SHARED), 'exec'), globals())
    source_tree = ast.parse(DATASETS[ds]['source'].read_text(encoding='utf-8-sig'))
    SPECIAL_TOKENS, PUNCT_SET = source_assignment('SPECIAL_TOKENS'), source_assignment('PUNCT_SET')
    assert TIE_DRAWS == 5 and BOOTSTRAP_DRAWS == 2000 and SEED == 42
    out = out_dir(ds)
    st = json.loads((out / 'C_STATUS.json').read_text(encoding='utf-8'))
    assert st['state'] == 'complete'
    saved = saved_scores(ds)
    nw = pd.read_parquet(out / 'C_token_scores.parquet')[['sentence_id', 'position', 'token', 'norm_weighted']]
    sc = saved.merge(nw, on=['sentence_id', 'position'], suffixes=('', '_nw'), validate='one_to_one')
    assert len(sc) == len(saved) == len(nw) and (sc.token == sc.token_nw).all()
    freq = train_frequencies(ds, out)
    t0 = time.time()
    rows = []
    for sid, f in sc.groupby('sentence_id', sort=False):
        f = f.sort_values('position')
        groups = word_groups(f.token.tolist())
        n = len(groups)
        if n == 0:
            continue
        is_fw = np.array([g['word'].lower() in STOPWORDS for g in groups])
        logf = np.log1p([freq.get(g['word'].lower(), 0) for g in groups])
        k = min(3, n)
        rng_tie = np.random.default_rng([SEED, sentence_seed(sid), 1])          # as in evaluate_sentence
        tie_keys = [rng_tie.permutation(n) for _ in range(TIE_DRAWS)]
        for m in METHODS:
            u = group_scores(f[m].to_numpy(), groups)
            status = map_diagnostics(u)['status']
            orders = [rank_groups(u)] if status == 'strict' else [rank_groups(u, key) for key in tie_keys]
            share = float(np.mean([is_fw[o[:k]].mean() for o in orders]))
            rho = np.nan
            if n >= 3 and np.ptp(u) > 0 and np.ptp(logf) > 0:
                rho = float(scipy.stats.spearmanr(u, logf).statistic)
            rows.append(dict(dataset=ds, sentence_id=sid, method=m, n_words=n, k=k, status=status,
                             fw_share_top3=share, chance_share=float(is_fw.mean()), spearman_logfreq=rho,
                             top_words=' | '.join(groups[i]['word'] for i in orders[0][:k])))
    per_text = pd.DataFrame(rows)
    assert per_text.sentence_id.nunique() == DATASETS[ds]['n_texts'] - (sc.groupby('sentence_id').apply(
        lambda f: len(word_groups(f.sort_values('position').token.tolist())) == 0).sum())
    per_text.to_csv(out / 'C_per_text.csv', index=False)
    print(f'{ds}: {per_text.sentence_id.nunique()} texts, {time.time() - t0:.0f}s', flush=True)

    summ = []
    chance = per_text[per_text.method == METHODS[0]].chance_share
    c_lo, c_hi = bootstrap_ci_batched(chance, seed_offset=40_000)
    for mi, m in enumerate(METHODS):
        p = per_text[per_text.method == m]
        lo, hi = bootstrap_ci_batched(p.fw_share_top3, seed_offset=40_100 + mi)
        r = p.spearman_logfreq.dropna()
        r_lo, r_hi = bootstrap_ci_batched(r, seed_offset=40_200 + mi)
        summ.append(dict(dataset=ds, method=m, n_texts=len(p), fw_share=p.fw_share_top3.mean(), fw_lo=lo, fw_hi=hi,
                         chance=chance.mean(), chance_lo=c_lo, chance_hi=c_hi, n_texts_rho=len(r),
                         rho=r.mean(), rho_lo=r_lo, rho_hi=r_hi, share_not_strict=(p.status != 'strict').mean()))
    # paired: norm-weighted minus each other method, function-word share (per text)
    piv = per_text.pivot(index='sentence_id', columns='method', values='fw_share_top3')
    for mi, m in enumerate(METHODS[:-1]):
        d = piv['norm_weighted'] - piv[m]
        lo, hi = bootstrap_ci_batched(d, seed_offset=40_300 + mi)
        summ.append(dict(dataset=ds, method=f'norm_weighted_minus_{m}', n_texts=len(d), fw_share=d.mean(), fw_lo=lo,
                         fw_hi=hi))
    summ = pd.DataFrame(summ)
    summ.to_csv(out / 'C_summary.csv', index=False)
    all_summ.append(summ)

summ = pd.concat(all_summ, ignore_index=True)
pd.set_option('display.width', 200)
print(summ.round(3).to_string(index=False))
