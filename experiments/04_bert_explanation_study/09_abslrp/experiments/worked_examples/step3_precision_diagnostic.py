"""Two-example CPU float64 diagnostic prompted by near-cancelling contrast maps.
Not the Step 4 20-text CPU/GPU precision gate.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'abslrp_bert'
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key,rel in [('TMP','tmp'),('TEMP','tmp'),('MPLCONFIGDIR','tmp/matplotlib')]: os.environ[key]=str(EXP/rel)
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
from bert_abslrp import BertAbsLRP
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
rows=[]
for DS,DID in [('sst2','S9'),('agnews','D1')]:
    ns=dict(globals());setup=EXP/'code/abslrp_setup.py'
    exec(compile(setup.read_text(encoding='utf-8'),str(setup),'exec'),ns)
    folder=EXP/'outputs/examples'/DID
    meta=json.loads((folder/'metadata.json').read_text())
    inputs=ns['tokenizer'](meta['text'],return_tensors='pt')
    model=ns['model'].double().eval()
    result=BertAbsLRP(model).explain(inputs)
    groups=ns['word_groups'](meta['tokens'])
    saved=pd.read_csv(folder/'word_scores.csv')
    np.savez_compressed(folder/'float64_word_scores.npz',**{k:v.numpy() for k,v in result['scores'].items()})
    for method,score in result['scores'].items():
        a=saved[saved.method==method].sort_values('word_index').score.to_numpy()
        b=ns['group_scores'](score,groups)
        rho=float(scipy.stats.spearmanr(a,b).statistic)
        rows.append(dict(demo_id=DID,method=method,spearman_cpu_float32_vs_cpu_float64=rho,
                         float32_top=meta['words'][int(a.argmax())],float64_top=meta['words'][int(b.argmax())],
                         same_top=bool(a.argmax()==b.argmax()),max_abs_difference=float(abs(a-b).max())))
    pos=result['relevance']['target']['word'];neg=result['relevance']['others']['word']
    contrast=result['relevance']['contrast']['word']
    original=np.load(folder/'intermediate_relevance.npz')
    details=dict(float32_word_relevance_l1=float(np.abs(original['contrast__word']).sum()),
                 float64_word_relevance_l1=float(contrast.abs().sum()),
                 float32_target_others_cosine=float(F.cosine_similarity(torch.from_numpy(original['target__word']).flatten(),torch.from_numpy(original['others__word']).flatten(),dim=0)),
                 float64_target_others_cosine=float(F.cosine_similarity(pos.flatten(),neg.flatten(),dim=0)),
                 float64_max_word_score=float(ns['group_scores'](result['scores']['abslrp'],groups).max()),
                 float32_target_word_l1=float(np.abs(original['target__word']).sum()),
                 float32_others_word_l1=float(np.abs(original['others__word']).sum()))
    (folder/'cancellation_diagnostic.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    print(DID,json.dumps(details),flush=True)
pd.DataFrame(rows).to_csv(EXP/'outputs/examples/precision_diagnostic.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
