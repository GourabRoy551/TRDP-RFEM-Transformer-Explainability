"""Assert saved outputs, register verified numbers and mark Step 3 complete."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'abslrp_bert'
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(EXP/'tmp/matplotlib')
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
numbers=json.loads((EXP/'abslrp_numbers.json').read_text(encoding='utf-8-sig'))
for did in ['S9','D1']:
    folder=EXP/'outputs/examples'/did
    meta=json.loads((folder/'metadata.json').read_text())
    table=pd.read_csv(folder/'word_scores.csv')
    arrays=np.load(folder/'intermediate_relevance.npz',allow_pickle=False)
    methods=table.method.unique()
    assert len(methods)==9 and table.shape[0]==9*meta['n_words']
    assert np.isfinite(table.score).all()
    for method in methods:
        scores=table[table.method==method].sort_values('word_index')
        maximum=float(scores.score.max())
        top=scores[scores.top].word.tolist()
        assert top==meta['top_words'][method]['words']
        assert abs(maximum-meta['top_words'][method]['score'])<1e-12
        numbers[f'STEP3_{did}_{method}_top']=dict(words=top,score=maximum)
    target=meta['target']
    logits=torch.from_numpy(arrays['logits'])
    probability=float(logits.softmax(-1)[0,target])
    assert probability==meta['probability']
    numbers[f'STEP3_{did}_predicted_probability']=probability
    diagnostic=json.loads((folder/'cancellation_diagnostic.json').read_text())
    assert np.isclose(np.abs(arrays['contrast__word']).sum(),diagnostic['float32_word_relevance_l1'],rtol=1e-12,atol=1e-12)
    for key in ['float32_word_relevance_l1','float64_word_relevance_l1','float64_target_others_cosine']:
        numbers[f'STEP3_{did}_{key}']=diagnostic[key]
precision=pd.read_csv(EXP/'outputs/examples/precision_diagnostic.csv')
assert len(precision)==6 and precision.same_top.all()
for r in precision.itertuples():
    numbers[f'STEP3_{r.demo_id}_{r.method}_cpu_precision_spearman']=r.spearman_cpu_float32_vs_cpu_float64
v2=pd.read_csv(EXP/'figures/V2_S9_draft.csv')
row=v2[(v2.attention_layer==6)&(v2.token=='[SEP]')].iloc[0]
numbers['STEP3_S9_layer6_SEP_attention']=float(row.attention)
numbers['STEP3_S9_layer6_SEP_addressed_relevance']=float(row.raw_relevance)
v1=pd.read_csv(EXP/'figures/V1_D1_draft.csv')
for word in ['general','sarajevo']:
    value=float(v1[(v1.layer==0)&(v1.token==word)].raw_relevance.iloc[0])
    numbers[f'STEP3_D1_hidden0_{word}']=value
(EXP/'abslrp_numbers.json').write_text(json.dumps(numbers,indent=2),encoding='utf-8')
manifest=json.loads((EXP/'figures/STEP3_FIGURE_MANIFEST.json').read_text())
assert len(manifest['figures'])==6
for figure in manifest['figures']:
    for suffix in ['png','pdf','csv']:
        assert (EXP/'figures'/f"{figure['name']}.{suffix}").stat().st_size>0
    assert len(pd.read_csv(EXP/'figures'/f"{figure['name']}.csv"))==figure['plotted_rows']
manifest.update(visually_inspected=True,inspection='All six PNGs viewed. R6 title spacing fixed; both revised R6 PNGs re-viewed.')
(EXP/'figures/STEP3_FIGURE_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
preservation=(EXP/'preservation/STEP3_VERIFICATION.txt').read_text(encoding='utf-8-sig')
assert preservation.count('files, identical')==4 and 'tools: identical' in preservation
status=dict(step=3,state='complete',complete=True,device='cpu',env=ENV,examples=['S9','D1'],
            score_maps_per_example=9,random_control_orders_per_example=5,figures=6,
            figures_visually_inspected=True,protected_files_verified=10723,protected_files_changed=0,
            gpu_computation=False,masking_evaluation=False,next_step=4,awaiting='next',
            source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           [EXP/'code/run_step3_examples.py',EXP/'code/step3_precision_diagnostic.py',EXP/'code/step3_figures.py',Path(__file__)]})
(EXP/'outputs/examples/STEP3_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print(json.dumps(status,indent=2))
