"""Verify V6 membership equals the original frozen helper on every plotted word."""
from experiment_common import *
from baseline_data import NEW
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
rows=[]
for ds in ['sst2','agnews']:
    ns=dict(globals());exec_shared(ds,ns)
    sources={'abslrp':read_chunks(EXP/'outputs'/ds,'token_scores'),
             'raw_attention':read_chunks(SAVED_RUNS[ds]['ours'],'token_scores'),
             'kernel_shap':read_chunks(NEW['kernel_shap'](ds),'token_scores')}
    for method,frame in sources.items():
        n_words=0
        for sid,t in frame.groupby('sentence_id',sort=False):
            tokens=t.sort_values('position').token.tolist();groups=ns['word_groups'](tokens)
            labels=token_group_labels(tokens,ns['word_groups'],ns['is_punctuation_token'])
            for g in groups:
                expected='function' if g['word'].lower() in STOPWORDS else 'content'
                assert all(labels[p]==expected for p in g['positions']),(ds,method,sid,g)
            n_words+=len(groups)
        rows.append(dict(dataset=ds,method=method,n_texts=frame.sentence_id.nunique(),word_labels_checked=n_words,differences=0))
write_json(EXP/'outputs/checks/function_word_labels.json',rows)
print(rows,flush=True)
