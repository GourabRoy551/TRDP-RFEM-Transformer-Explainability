"""V3/V4/V6 dataset summaries from saved intermediates and frozen baseline maps."""
from experiment_common import *
from baseline_data import NEW
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
exec_shared('sst2',globals())
FIG=EXP/'figures';TABLES=EXP/'tables';manifest=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'pdf.fonttype':42})

def save(fig,name,rows):
    frame=pd.DataFrame(rows);frame.to_csv(FIG/(name+'.csv'),index=False)
    saved=pd.read_csv(FIG/(name+'.csv'));assert len(saved)==len(frame)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
    manifest.append(dict(name=name,rows=len(frame)))

def head_plot(values,name,title):
    fig,ax=plt.subplots(figsize=(9,8),layout='constrained')
    im=ax.imshow(values*100,cmap='Blues',vmin=0,vmax=max(100/12,float(values.max()*100)),aspect='equal')
    for l in range(12):
        for h in range(12): ax.text(h,l,f'{values[l,h]*100:.1f}',ha='center',va='center',fontsize=8,
                                    color='white' if values[l,h]*100>float(values.max()*100)*.65 else '#17263D')
    ax.set_xticks(range(12),range(1,13));ax.set_yticks(range(12),range(1,13));ax.set_xlabel('Attention head');ax.set_ylabel('BERT layer');ax.set_title(title)
    fig.colorbar(im,ax=ax,label='Within-layer head share (%)')
    save(fig,name,[dict(layer=l+1,head=h+1,share=float(values[l,h])) for l in range(12) for h in range(12)])

example=np.load(EXP/'outputs/examples/S9/intermediate_relevance.npz',allow_pickle=False)
masses=sum(np.abs(example['contrast__'+k][:,0]).sum((-1,-2)) for k in ['q','k','v'])
shares=masses/masses.sum(-1,keepdims=True)
head_plot(shares,'V3_S9','V3 | SST-2, n=1 (S9); contrastive Q/K/V head shares')
group_rows=[];head_all=[];branch_all=[]
stopword_text=(S1_DIR/'stopwords.txt').read_text(encoding='utf-8')
assert stopword_text=='\n'.join(sorted(STOPWORDS))+'\n'
for ds in ['sst2','agnews']:
    state=json.loads((EXP/'outputs'/ds/'STATUS.json').read_text());assert state['complete']
    files=sorted((EXP/'outputs'/ds/'texts').glob('*/relevance_aggregates.npz'))
    assert len(files)==DATASETS[ds]['n_texts']
    head_samples=[];att_samples=[];ff_samples=[]
    for path in files:
        with np.load(path,allow_pickle=False) as data:
            mass=sum(data['contrast__'+k+'_head_mass'] for k in ['q','k','v'])
            total=mass.sum(-1,keepdims=True)
            head_samples.append(np.divide(mass,total,out=np.full_like(mass,np.nan),where=total!=0))
            a=data['contrast__attention_mass'];f=data['contrast__ffn_mass']
            att_samples.append(np.divide(a,a.sum(-1,keepdims=True),out=np.full_like(a,np.nan),where=a.sum(-1,keepdims=True)!=0))
            ff_samples.append(np.divide(f,f.sum(-1,keepdims=True),out=np.full_like(f,np.nan),where=f.sum(-1,keepdims=True)!=0))
    hs=np.stack(head_samples);a=np.stack(att_samples);f=np.stack(ff_samples)
    mean=np.nanmean(hs,axis=0)
    head_plot(mean,'V3_'+ds,f'V3 | {DATASETS[ds]["label"]}, n={len(files)}; mean contrastive head shares')
    for i,path in enumerate(files):
        for l in range(12):
            for h in range(12): head_all.append(dict(dataset=ds,sentence_id=path.parent.name,layer=l+1,head=h+1,share=float(hs[i,l,h])))
    # Three-route visualization is a defined hierarchy of local splits, not
    # a globally conserved contribution decomposition. Original splits retained.
    joint=np.stack([(1-f[:,:,0])*(1-a[:,:,0]),(1-f[:,:,0])*a[:,:,0],f[:,:,0]],axis=-1)
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True,layout='constrained');rows=[]
    for ax,values,names,tag in zip(axes,[a[:,:,::-1],f[:,:,::-1],joint],
        [['Skip','Attention'],['Skip','FFN'],['Skip','Attention','FFN']],['Attention residual','FFN residual','Hierarchical local-share convention']):
        means=np.nanmean(values,axis=0);bottom=np.zeros(12)
        for component,label in enumerate(names):
            color={'Skip':'#8C8C8C','Attention':'#0072B2','FFN':'#E69F00'}[label]
            ax.bar(range(1,13),means[:,component],bottom=bottom,color=color,label=label)
            for layer in range(12):
                x=values[:,layer,component];x=x[np.isfinite(x)];lo,hi=bootstrap_ci_batched(x,seed_offset=200+layer+component)
                ax.text(layer+1,bottom[layer]+means[layer,component]/2,f'{means[layer,component]:.2f}',ha='center',va='center',fontsize=9,color='white' if label in ['Attention','Skip'] else '#17263D')
                ax.errorbar(layer+1,bottom[layer]+means[layer,component],yerr=[[means[layer,component]-lo],[hi-means[layer,component]]],fmt='none',ecolor='#333333',capsize=2,lw=.6)
                rows.append(dict(dataset=ds,n=len(x),split=tag,component=label,layer=layer+1,mean=means[layer,component],ci_low=lo,ci_high=hi))
            bottom+=means[:,component]
        ax.set_ylim(0,1.1);ax.set_ylabel('Local share');ax.set_title(tag,loc='left',fontsize=11);ax.legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1.0),fontsize=8,frameon=False)
    axes[-1].set_xticks(range(1,13));axes[-1].set_xlabel('BERT layer')
    fig.suptitle(f'V4 | {DATASETS[ds]["label"]}, n={len(files)}; raw relevance branch shares')
    fig.get_layout_engine().set(rect=(0,.035,1,.96))
    fig.text(.5,.006,'CIs describe component heights, offset by other mean heights; not uncertainty in the fixed total of 1.',ha='center',fontsize=8)
    save(fig,'V4_'+ds,rows)
    for i,path in enumerate(files):
        for l in range(12): branch_all.append(dict(dataset=ds,sentence_id=path.parent.name,layer=l+1,
            attention_branch=float(a[i,l,0]),attention_skip=float(a[i,l,1]),ffn_branch=float(f[i,l,0]),ffn_skip=float(f[i,l,1])))
    ns=dict(globals());exec_shared(ds,ns)
    sources={'abslrp':read_chunks(EXP/'outputs'/ds,'token_scores'),
             'raw_attention':read_chunks(SAVED_RUNS[ds]['ours'],'token_scores'),
             'kernel_shap':read_chunks(NEW['kernel_shap'](ds),'token_scores')}
    for method,frame in sources.items():
        for sid,t in frame.groupby('sentence_id',sort=False):
            t=t.sort_values('position');groups=ns['word_groups'](t.token.tolist())
            score=ns['group_scores'](t[method].to_numpy(),groups);positive=np.maximum(score,0);total=positive.sum()
            labels=token_group_labels(t.token.tolist(),ns['word_groups'],ns['is_punctuation_token'])
            fw=np.array([labels[g['positions'][0]]=='function' for g in groups])
            group_rows.append(dict(dataset=ds,sentence_id=sid,method=method,defined=bool(total>0),
                                   function=float(positive[fw].sum()/total) if total>0 else np.nan,
                                   content=float(positive[~fw].sum()/total) if total>0 else np.nan))
pd.DataFrame(head_all).to_parquet(TABLES/'ABS_head_shares_per_text.parquet',index=False)
pd.DataFrame(branch_all).to_parquet(TABLES/'ABS_residual_shares_per_text.parquet',index=False)
pd.DataFrame(group_rows).to_csv(TABLES/'ABS_group_shares_per_text.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');rows=[]
for ax,ds in zip(axes,['sst2','agnews']):
    for j,method in enumerate(['abslrp','raw_attention','kernel_shap']):
        subset=pd.DataFrame(group_rows).query('dataset == @ds and method == @method')
        for off,group,color in [(-.18,'function','#CC79A7'),(.18,'content','#009E73')]:
            x=subset[group].dropna().to_numpy();lo,hi=bootstrap_ci_batched(x,seed_offset=300+j)
            val=float(x.mean());ax.bar(j+off,val,width=.34,color=color,label=group if j==0 else None,yerr=[[val-lo],[hi-val]],capsize=3)
            ax.text(j+off,hi+.018,f'{val:.3f}',ha='center',fontsize=10)
            rows.append(dict(dataset=ds,method=method,group=group,n=len(x),undefined=len(subset)-len(x),mean=val,ci_low=lo,ci_high=hi))
    ax.set_xticks(range(3),['absLRP','Raw attention','Kernel SHAP']);ax.set_ylim(0,1.12)
    ax.set_title(f'{DATASETS[ds]["label"]}, n={DATASETS[ds]["n_texts"]} (defined counts in CSV)');ax.set_ylabel('Share of positive word relevance');ax.legend()
fig.suptitle('V6 | Frozen function/content groups; excludes special tokens and punctuation')
save(fig,'V6_group_shares',rows)
write_json(FIG/'LAYER_FIGURE_MANIFEST.json',dict(figures=manifest,visually_inspected=False,
    head_definition='Absolute Q+K+V relevance before joint projection, normalized across heads within each layer',
    hierarchical_definition='FFN=f; attention=(1-f)*a; skip=(1-f)*(1-a), where f/a are local transformed-branch raw-mass shares'))
