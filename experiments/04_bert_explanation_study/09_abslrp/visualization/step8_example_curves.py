"""CPU deletion curves for saved S9/D1 maps; no explanation is rerun."""
from experiment_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
torch.set_num_threads(4)
manifest=[]
for DS,DID in [('sst2','S9'),('agnews','D1')]:
    ns=dict(globals());setup=EXP/'code/abslrp_setup.py';exec(compile(setup.read_text(),str(setup),'exec'),ns)
    folder=EXP/'outputs/examples'/DID;meta=json.loads((folder/'metadata.json').read_text())
    tokenizer,model=ns['tokenizer'],ns['model'];inputs=tokenizer(meta['text'],return_tensors='pt')
    with torch.no_grad(): probabilities=model(**inputs).logits.softmax(-1)[0]
    groups=ns['word_groups'](meta['tokens']);table=pd.read_csv(folder/'word_scores.csv');maps={}
    for method in table.method.unique():
        score=torch.zeros(len(meta['tokens']),dtype=torch.float64)
        values=table[table.method==method].sort_values('word_index').score.to_numpy()
        for group,value in zip(groups,values): score[group['positions'][0]]=float(value)
        assert np.array_equal(ns['group_scores'](score,groups),values)
        maps[method]=score
    ns['scorer']=model;ns['SCORE_DEVICE']=torch.device('cpu')
    ns['explanation_token_scores']=lambda r:r['scores'];ns['explanation_runtime']=lambda t:{}
    r=dict(sid=DID,label=meta['target'],prediction=meta['target'],probabilities=probabilities,
           input_ids=inputs['input_ids'][0],tokens=meta['tokens'],scores=maps,timing={})
    result=ns['evaluate_sentence'](r);per=ns['collapse_metrics'](result['metrics'])
    assert np.abs(result['metrics'].lerf_auc-result['metrics'].iauc).max()<=1e-12
    result['curves'].to_parquet(folder/'curves_all.parquet',index=False)
    per.to_csv(folder/'per_sentence_all.csv',index=False)
    rows=[];fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    for method in METHOD_ORDER:
        curve=result['curves'][(result['curves'].method==method)&(result['curves'].direction=='deletion_morf')]
        order_ids=[o for o in curve.order_id.unique() if o.startswith(('random_ties','permutation'))]
        if order_ids: curve=curve[curve.order_id.isin(order_ids)]
        else: curve=curve[curve.order_id=='position_ties']
        averaged=curve.groupby('q').probability.mean();dauc=float(per[per.method==method].dauc.iloc[0])
        ax.plot(averaged.index,averaged.values,label=f'{LABELS[method]} ({dauc:.3f})',color=COLORS[method],ls=':' if method=='random_control' else '-',marker='o',ms=3)
        # Mark the midpoint probability on each curve, retaining every point in CSV.
        midpoint=len(averaged)//2
        ax.annotate(f'{averaged.iloc[midpoint]:.2f}',(averaged.index[midpoint],averaged.iloc[midpoint]),
                    xytext=(4,(METHOD_ORDER.index(method)%3-1)*9),textcoords='offset points',fontsize=7,color=COLORS[method])
        for q,p in averaged.items(): rows.append(dict(dataset=DS,demo_id=DID,method=method,q=q,probability=p,dauc=dauc))
    ax.set_title(f'R7 | {DATASETS[DS]["label"]}, n=1 ({DID}); deletion most relevant first')
    ax.set_xlabel('Fraction of words masked');ax.set_ylabel(f'Probability of {meta["predicted_class"]}')
    ax.legend(title='Method (DAUC, lower is better)',bbox_to_anchor=(1.01,1),loc='upper left',fontsize=8)
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2)
    fig.savefig(EXP/'figures'/f'R7_{DID}.pdf',bbox_inches='tight');fig.savefig(EXP/'figures'/f'R7_{DID}.png',dpi=200,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(rows).to_csv(EXP/'figures'/f'R7_{DID}.csv',index=False)
    checked_numbers(f'EXAMPLE_{DID}_metrics',folder/'per_sentence_all.csv')
    manifest.append(dict(name=f'R7_{DID}',n_words=len(groups)))
write_json(EXP/'figures/CURVE_FIGURE_MANIFEST.json',dict(figures=manifest,visually_inspected=False))
