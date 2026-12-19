"""Check the seven saved methods' raw metric identities without rerunning them."""
from experiment_common import *
from baseline_data import SOURCES,NEW
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
rows=[]
for ds in ['sst2','agnews']:
    folders={**SOURCES[ds],**{m:fn(ds) for m,fn in NEW.items()}};cache={}
    for method,folder in folders.items():
        if folder not in cache:cache[folder]=read_chunks(folder,'metrics_all_orders')
        t=cache[folder];t=t[t.method==method]
        assert t.sentence_id.nunique()==DATASETS[ds]['n_texts']
        identity=float((t.lerf_auc-t.iauc).abs().max())
        delta=float((t.delta_af-(t.iauc-t.dauc)).abs().max())
        assert identity<=1e-12 and delta<=1e-12,(ds,method,identity,delta)
        rows.append(dict(dataset=ds,method=method,n_texts=t.sentence_id.nunique(),n_orders=len(t),lerf_iauc_max_error=identity,
                         delta_identity_max_error=delta,source=str(folder)))
path=EXP/'outputs/checks/saved_baseline_identities.csv';pd.DataFrame(rows).to_csv(path,index=False)
checked_numbers('SAVED_BASELINE_IDENTITIES',path)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
