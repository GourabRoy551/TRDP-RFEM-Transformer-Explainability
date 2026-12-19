"""The exact SOURCES/NEW mapping used by kshap_combined; read-only."""
from experiment_common import *
S2=AGN/'04_kernel_shap'
SST2_CMP=SST2_ROOT/'comparison/outputs/comparison_20261019T130547_262107Z/validation'
SOURCES={'sst2':{'raw_attention':SST2_CMP,'meghna_rfem':SST2_CMP,'random_control':SST2_CMP,
                 'rfem_K0.0':SAVED_RUNS['sst2']['ours'],'attention_rollout':SAVED_RUNS['sst2']['ours']},
         'agnews':{'raw_attention':SAVED_RUNS['agnews']['ours'],'random_control':SAVED_RUNS['agnews']['ours'],
                   'rfem_K0.0':SAVED_RUNS['agnews']['ours'],'attention_rollout':SAVED_RUNS['agnews']['ours'],
                   'meghna_rfem':SAVED_RUNS['agnews']['meghna']}}
SPLITS={'sst2':'validation','agnews':'main'}
NEW={'norm_weighted':lambda ds:S1_DIR/'outputs'/ds/'D_full'/SPLITS[ds],
     'kernel_shap':lambda ds:S2/'outputs'/ds/SPLITS[ds]}

def baseline_tables(ds):
    tables={};folders={**SOURCES[ds],**{k:fn(ds) for k,fn in NEW.items()}}
    cache={}
    for method,folder in folders.items():
        if folder not in cache: cache[folder]=read_chunks(folder,'per_sentence')
        frame=cache[folder]
        table=frame[frame.method==method].copy()
        for col in ['evaluable','arbitrary_order','single_word']:
            table[col]=table[col].astype(str).str.lower().eq('true')
        tables[method]=table
    return tables

def reconstruct_baselines(ds,bootstrap):
    tables=baseline_tables(ds)
    old=pd.read_csv(S2/f'ALL_main_table_{ds}.csv')
    rows=[]
    for method in old.method:
        t=tables[method];ev=t[t.evaluable]
        row=dict(dataset=ds,method=method,label=LABELS[method],n_texts=len(t),used=len(ev),excluded=len(t)-len(ev),
                 excluded_empty_or_constant=int(t.arbitrary_order.sum()),excluded_single_word=int((t.single_word&~t.arbitrary_order).sum()))
        for i,metric in enumerate(['dauc','iauc','delta_af']):
            lo,hi=bootstrap(ev[metric].to_numpy(),seed_offset=i)
            row.update({metric:float(ev[metric].mean()),metric+'_ci_low':lo,metric+'_ci_high':hi})
        rows.append(row)
    result=pd.DataFrame(rows)[old.columns]
    pd.testing.assert_frame_equal(result,old,check_exact=False,rtol=1e-12,atol=1e-12)
    return result,tables
