"""CPU comparison; --baselines-only may run while Step 5 GPU jobs run."""
from experiment_common import *
from baseline_data import reconstruct_baselines,S2
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
exec_shared('sst2',globals())
TABLES=EXP/'tables';TABLES.mkdir(exist_ok=True)
baseline_only='--baselines-only' in sys.argv
verification=[];runtime_rows=[];topic_rows=[]
for ds in ['sst2','agnews']:
    original,tables=reconstruct_baselines(ds,bootstrap_ci_batched)
    out=TABLES/f'REPRODUCED_main_table_{ds}.csv'
    original.to_csv(out,index=False)
    verification.append(dict(dataset=ds,rows=7,max_allowed_numeric_difference=1e-12,passed=True))
    if baseline_only: continue
    full=EXP/'outputs'/ds
    state=json.loads((full/'STATUS.json').read_text());assert state['complete'] and state['completed']==DATASETS[ds]['n_texts']
    p=pd.read_csv(full/'per_sentence.csv')
    for col in ['evaluable','arbitrary_order','single_word']: p[col]=p[col].astype(str).str.lower().eq('true')
    for method in ['abslrp','abslrp_target','grad_x_input']:
        t=p[p.method==method].copy()
        assert t.sentence_id.nunique()==len(t)==DATASETS[ds]['n_texts']
        tables[method]=t
    random=p[p.method=='random_control'].set_index('sentence_id').delta_af
    old=tables['random_control'].set_index('sentence_id').delta_af
    assert float((random-old.loc[random.index]).abs().max())<1e-4
    rows=[]
    for method in METHOD_ORDER:
        t=tables[method];ev=t[t.evaluable]
        row=dict(dataset=ds,method=method,label=LABELS[method],n_texts=len(t),used=len(ev),excluded=len(t)-len(ev))
        for i,metric in enumerate(['dauc','iauc','delta_af']):
            lo,hi=bootstrap_ci_batched(ev[metric].to_numpy(),seed_offset=i)
            row.update({metric:float(ev[metric].mean()),metric+'_ci_low':lo,metric+'_ci_high':hi})
        rows.append(row)
    main=pd.DataFrame(rows);path=TABLES/f'ABS_main_table_{ds}.csv';main.to_csv(path,index=False)
    # Assert the seven rows again after inclusion of the new methods.
    for r in original.itertuples():
        target=main.set_index('method').loc[r.method]
        for metric in ['dauc','iauc','delta_af']:
            for key in [metric,metric+'_ci_low',metric+'_ci_high']:
                assert abs(target[key]-getattr(r,key))<=1e-12
    checked_numbers(f'ABS_main_{ds}',path)
    paired=[]
    comparisons=['raw_attention','norm_weighted','meghna_rfem','kernel_shap','abslrp_target','grad_x_input']
    for i,other in enumerate(comparisons):
        a=tables['abslrp'].set_index('sentence_id');b=tables[other].set_index('sentence_id')
        ids=a.index[a.evaluable].intersection(b.index[b.evaluable]);d=(a.loc[ids,'delta_af']-b.loc[ids,'delta_af']).to_numpy()
        lo,hi=bootstrap_ci_batched(d,seed_offset=60+i)
        paired.append(dict(dataset=ds,first='abslrp',second=other,n=len(d),mean_diff=float(d.mean()),ci_low=lo,ci_high=hi,
                           wilcoxon_p=float(scipy.stats.wilcoxon(d).pvalue) if np.any(d!=0) else 1.,
                           share_first_better=float((d>0).mean()),share_tied=float((d==0).mean())))
    path=TABLES/f'ABS_paired_{ds}.csv';pd.DataFrame(paired).to_csv(path,index=False);checked_numbers(f'ABS_paired_{ds}',path)
    if ds=='agnews':
        for method,t in tables.items():
            for label,name in TOPICS.items():
                x=t[t.evaluable & pd.to_numeric(t.gold_label).eq(label)].delta_af
                lo,hi=bootstrap_ci_batched(x.to_numpy(),seed_offset=100+label)
                topic_rows.append(dict(method=method,label=LABELS[method],topic=name,n=len(x),delta_af=float(x.mean()),ci_low=lo,ci_high=hi))
    runtime=pd.read_csv(S2/'ALL_runtime.csv');runtime=runtime[runtime.dataset==ds]
    for row in runtime.itertuples():
        runtime_rows.append(dict(dataset=ds,method=row.method,label=LABELS[row.method],median_s_per_text_gpu=row.median_s_per_text_gpu,how=row.how))
    timing=pd.read_csv(full/'timing.csv')
    for method in ['abslrp','abslrp_target','grad_x_input']:
        runtime_rows.append(dict(dataset=ds,method=method,label=LABELS[method],median_s_per_text_gpu=float(timing[method].median()),
                                 how='Synchronized GPU forward + explanation, full run; per-operation audits included'))
    print(ds,main[['method','used','delta_af']].to_string(index=False),flush=True)
pd.DataFrame(verification).to_csv(TABLES/'BASELINE_REPRODUCTION.csv',index=False)
if not baseline_only:
    for name,rows in [('ABS_runtime',runtime_rows),('ABS_per_topic_agnews',topic_rows)]:
        path=TABLES/(name+'.csv');pd.DataFrame(rows).to_csv(path,index=False);checked_numbers(name,path)
    write_json(EXP/'outputs/STEP6_STATUS.json',dict(step=6,state='complete',baseline_rows_reproduced=14,env=ENV))
print('BASELINES_REPRODUCED',verification)
