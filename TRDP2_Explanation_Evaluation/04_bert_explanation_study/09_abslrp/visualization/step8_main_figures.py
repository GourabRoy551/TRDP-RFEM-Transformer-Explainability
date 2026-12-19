"""Presentation figures R1-R5 from verified Step 6 tables, no model calls."""
from experiment_common import *
from matplotlib.patches import Rectangle
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
FIG=EXP/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':11,'pdf.fonttype':42})
manifest=[]

def save(fig,name,frame):
    frame.to_csv(FIG/(name+'.csv'),index=False)
    saved=pd.read_csv(FIG/(name+'.csv'));assert len(saved)==len(frame)
    for col in frame.select_dtypes(include='number').columns:
        assert np.allclose(saved[col],frame[col],rtol=1e-12,atol=1e-12,equal_nan=True)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
    manifest.append(dict(name=name,rows=len(frame)))

def tidy(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#dddddd',lw=.6);ax.set_axisbelow(True)

main={ds:pd.read_csv(EXP/'tables'/f'ABS_main_table_{ds}.csv').set_index('method') for ds in ['sst2','agnews']}
order=[m for m in METHOD_ORDER if m!='random_control']
fig,axes=plt.subplots(1,2,figsize=(13,5.6),sharey=True,layout='constrained');rows=[]
for ax,ds in zip(axes,['sst2','agnews']):
    for j,m in enumerate(order):
        r=main[ds].loc[m];x=r.delta_af
        ax.barh(j,x,color=COLORS[m],height=.65,xerr=[[x-r.delta_af_ci_low],[r.delta_af_ci_high-x]],capsize=3)
        ax.text(.015 if x<0 else max(x,r.delta_af_ci_high)+.012,j,f'{x:+.3f}',va='center',fontsize=10)
        rows.append(dict(dataset=ds,method=m,n=int(r.used),mean=x,ci_low=r.delta_af_ci_low,ci_high=r.delta_af_ci_high))
    r=main[ds].loc['random_control'];ax.axvline(r.delta_af,ls=':',color=COLORS['random_control'],lw=2)
    ax.text(.98,.02,f'Random words: {r.delta_af:+.3f}',transform=ax.transAxes,ha='right',fontsize=9)
    rows.append(dict(dataset=ds,method='random_control',n=int(r.used),mean=r.delta_af,ci_low=r.delta_af_ci_low,ci_high=r.delta_af_ci_high))
    ax.set_xlim(min(-.1,float(main[ds].delta_af_ci_low.min())-.05),max(.75,float(main[ds].delta_af_ci_high.max())+.12))
    ax.set_title(f'{DATASETS[ds]["label"]}, n={DATASETS[ds]["n_texts"]:,} (used counts vary)');ax.set_xlabel('Delta A^F (higher is better)');tidy(ax)
axes[0].set_yticks(range(len(order)),[LABELS[m] for m in order]);axes[0].invert_yaxis()
fig.suptitle('R1 | Full-dataset faithfulness, mean and 95% bootstrap CI')
save(fig,'R1_main_delta',pd.DataFrame(rows))

fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained');rows=[]
for ri,ds in enumerate(['sst2','agnews']):
    for ci,metric in enumerate(['dauc','iauc','delta_af']):
        ax=axes[ri,ci]
        for j,m in enumerate(order):
            r=main[ds].loc[m];x=r[metric];lo=r[metric+'_ci_low'];hi=r[metric+'_ci_high']
            ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='o',color=COLORS[m],capsize=2)
            ax.text(hi+.008,j,f'{x:.3f}',va='center',fontsize=8)
            rows.append(dict(dataset=ds,method=m,metric=metric,n=int(r.used),mean=x,ci_low=lo,ci_high=hi))
        ax.axvline(main[ds].loc['random_control',metric],ls=':',color=COLORS['random_control'])
        rnd=main[ds].loc['random_control']
        rows.append(dict(dataset=ds,method='random_control',metric=metric,n=int(rnd.used),mean=rnd[metric],
                         ci_low=rnd[metric+'_ci_low'],ci_high=rnd[metric+'_ci_high']))
        ax.set_xlabel(f'Random words mean: {rnd[metric]:.3f}',fontsize=9)
        ax.set_yticks(range(len(order)),[LABELS[m] for m in order] if ci==0 else []);ax.invert_yaxis()
        ax.set_title(f'{DATASETS[ds]["label"]}, n={DATASETS[ds]["n_texts"]}: '+{'dauc':'DAUC down','iauc':'IAUC up','delta_af':'Delta A^F up'}[metric])
        ax.set_xlim(float(main[ds][metric+'_ci_low'].min())-.025,float(main[ds][metric+'_ci_high'].max())+.13);tidy(ax)
save(fig,'R2_three_metrics',pd.DataFrame(rows))

fig,axes=plt.subplots(1,2,figsize=(15,5),sharey=True,layout='constrained');rows=[]
comparisons=['raw_attention','norm_weighted','meghna_rfem','kernel_shap','abslrp_target','grad_x_input']
for ax,ds in zip(axes,['sst2','agnews']):
    p=pd.read_csv(EXP/'tables'/f'ABS_paired_{ds}.csv').set_index('second')
    for j,m in enumerate(comparisons):
        r=p.loc[m];ax.errorbar(r.mean_diff,j,xerr=[[r.mean_diff-r.ci_low],[r.ci_high-r.mean_diff]],fmt='o',color=COLORS[m],capsize=3)
        ax.text(r.ci_high+.012,j,f'{r.mean_diff:+.3f}; better {r.share_first_better:.1%}',va='center',fontsize=9)
        item=r.to_dict();item.update(dataset=ds,second=m);rows.append(item)
    ax.axvline(0,color='#555555',lw=.8);ax.set_xlim(float(p.ci_low.min())-.06,max(.15,float(p.ci_high.max())+.4))
    count=str(int(p.n.min())) if p.n.min()==p.n.max() else f'{int(p.n.min())}-{int(p.n.max())}'
    ax.set_title(f'{DATASETS[ds]["label"]}, n shared = {count}');ax.set_xlabel('absLRP minus comparator: paired Delta A^F');tidy(ax)
axes[0].set_yticks(range(6),[LABELS[m] for m in comparisons]);axes[0].invert_yaxis()
save(fig,'R3_paired_differences',pd.DataFrame(rows))

topic=pd.read_csv(EXP/'tables/ABS_per_topic_agnews.csv');matrix=topic.pivot(index='method',columns='topic',values='delta_af').loc[METHOD_ORDER,list(TOPICS.values())]
fig,ax=plt.subplots(figsize=(9,7),layout='constrained');bound=max(abs(matrix.to_numpy()).max(),.01)
im=ax.imshow(matrix,cmap='RdBu',vmin=-bound,vmax=bound,aspect='auto')
for i in range(10):
    for j in range(4): ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',color='white' if abs(matrix.iloc[i,j])>.6*bound else '#17263D',fontsize=11)
ax.set_xticks(range(4),TOPICS.values());ax.set_yticks(range(10),[LABELS[m] for m in METHOD_ORDER]);ax.set_title('R4 | AG News, n=1,000 (250 per topic); mean Delta A^F')
fig.colorbar(im,ax=ax,label='Delta A^F');save(fig,'R4_per_topic',topic)

runtime=pd.read_csv(EXP/'tables/ABS_runtime.csv');fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained');rows=[]
for ax,ds in zip(axes,['sst2','agnews']):
    rt=runtime[runtime.dataset==ds].set_index('method')
    for j,m in enumerate(order):
        x=float(rt.loc[m,'median_s_per_text_gpu']);y=float(main[ds].loc[m,'delta_af'])
        ax.plot(x,y,'o',color=COLORS[m],ms=7)
        locations={'raw_attention':(.0055,.39),'norm_weighted':(.012,.49),'meghna_rfem':(.025,.25),
            'attention_rollout':(.0055,.10 if ds=='sst2' else .17),'rfem_K0.0':(.006,-.12),
            'grad_x_input':(.045,-.025),'abslrp_target':(.11,.39),'abslrp':(.55,.15),'kernel_shap':(.8,.69)}
        ax.annotate(f'{LABELS[m]}\n{x:.3g}s; {y:+.3f}',(x,y),xytext=locations[m],textcoords='data',fontsize=8,
                    arrowprops=dict(arrowstyle='-',lw=.5,color=COLORS[m]))
        rows.append(dict(dataset=ds,method=m,seconds=x,delta_af=y))
    ratio=float(rt.loc['kernel_shap','median_s_per_text_gpu']/rt.loc['abslrp','median_s_per_text_gpu'])
    for item in rows[-len(order):]:item['kernelshap_abslrp_time_ratio']=ratio
    ax.text(.03,.97,f'Kernel SHAP / absLRP time: {ratio:.2f}x',transform=ax.transAxes,va='top',fontsize=10)
    ax.set_xscale('log');ax.set_xlim(.004,10);ax.set_ylim(-.2,.82)
    ax.set_title(f'{DATASETS[ds]["label"]}, n={DATASETS[ds]["n_texts"]}');ax.set_xlabel('Seconds / text (log; saved estimates included)');ax.set_ylabel('Mean Delta A^F');tidy(ax)
fig.suptitle('R5 | Practical timings: saved baseline estimates and measured new-method GPU times',fontsize=12)
fig.get_layout_engine().set(rect=(0,.035,1,.96))
fig.text(.5,.006,'New methods: synchronized full-run GPU forward + explanation. Some saved baselines combine forward and readout medians.',ha='center',fontsize=8)
save(fig,'R5_cost_faithfulness',pd.DataFrame(rows))
write_json(FIG/'MAIN_FIGURE_MANIFEST.json',dict(figures=manifest,visually_inspected=False))
