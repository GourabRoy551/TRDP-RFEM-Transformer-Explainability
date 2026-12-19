"""R8: Focus/chance plus short example mosaics, saved values only."""
from experiment_common import *
from matplotlib.patches import Rectangle
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
FIG=EXP/'figures';manifest=[];sst2_only='--sst2-only' in sys.argv
datasets=['sst2'] if sst2_only else ['sst2','agnews']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
summary=pd.read_csv(EXP/'tables'/('ABS_focus_sst2_complete.csv' if sst2_only else 'ABS_focus.csv'))
fig,axes=plt.subplots(1,len(datasets),figsize=(9 if sst2_only else 15,6.8),sharey=True,layout='constrained',squeeze=False)
axes=axes.flat
for ax,ds in zip(axes,datasets):
    frame=summary[summary.dataset==ds].set_index('method')
    for j,method in enumerate(METHOD_ORDER):
        r=frame.loc[method]
        if np.isfinite(r.focus):
            ax.barh(j,r.focus,color=COLORS[method],height=.6,xerr=[[r.focus-r.focus_ci_low],[r.focus_ci_high-r.focus]],capsize=2)
            ax.plot(r.chance,j,marker='D',mfc='white',mec='black',ms=5)
            ax.text(max(r.focus_ci_high,r.chance)+.012,j,f'{r.focus:.3f}; excess {r.focus_minus_chance:+.3f}\nchance {r.chance:.3f}',va='center',fontsize=8.5)
        else: ax.text(.05,j,'Undefined on all inputs',va='center',fontsize=9)
    ax.set_xlim(0,1.25);ax.set_xticks(np.arange(0,1.1,.2));ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2)
    n=500 if ds=='sst2' else 250
    ax.set_title(f'{DATASETS[ds]["label"]}, n={n} inputs'+(' (250 paired orders)' if ds=='sst2' else ''))
    ax.set_xlabel('Focus (bar), word-share chance (diamond)')
axes[0].set_yticks(range(10),[LABELS[m] for m in METHOD_ORDER]);axes[0].invert_yaxis()
fig.suptitle('R8 | Text-mosaic Focus: our adaptation; mean and 95% CI',fontsize=14)
focus_name='R8_focus_sst2_preview' if sst2_only else 'R8_focus'
fig.savefig(FIG/(focus_name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(focus_name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
summary.to_csv(FIG/(focus_name+'.csv'),index=False);manifest.append(dict(name=focus_name,rows=len(summary)))
for ds in datasets:
    mosaics=pd.read_csv(EXP/'outputs/mosaics'/f'mosaics_{ds}.csv')
    # Selection uses length, not observed attribution quality.
    row=mosaics.sort_values(['n_words','mosaic_id']).iloc[0]
    scores=pd.read_parquet(EXP/'outputs/mosaics'/ds/row.mosaic_id/'word_scores.parquet')
    words=json.loads(row.words);word_parts=json.loads(row.word_parts);target_part=int(row.target_part)
    chunks=[list(range(i,min(i+12,len(words)))) for i in range(0,len(words),12)]
    fig,axes=plt.subplots(len(chunks),1,figsize=(12,2.1*len(chunks)+1.3),squeeze=False,layout='constrained');plotted=[]
    for ax,idx in zip(axes.flat,chunks):
        vals=[]
        for method in ['abslrp','raw_attention']:
            raw=scores[scores.method==method].sort_values('word_index').score.to_numpy();scale=np.max(abs(raw)) or 1
            vals.append(raw[idx]/scale)
            for local,j in enumerate(idx): plotted.append(dict(dataset=ds,mosaic_id=row.mosaic_id,method=method,word_index=j,word=words[j],part=word_parts[j],
                target_part=target_part,raw_score=float(raw[j]),display_score=float(raw[j]/scale)))
        vals=np.asarray(vals);ax.imshow(vals,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
        for i in range(2):
            for j,value in enumerate(vals[i]):
                ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(value)>.6 else '#17263D')
                if word_parts[idx[j]]==target_part: ax.add_patch(Rectangle((j-.47,i-.44),.94,.88,fill=False,ec='black',lw=1.2))
        ax.set_xticks(range(len(idx)),[f'{word_parts[j]+1}:{words[j]}' for j in idx],rotation=35,ha='right',fontsize=8)
        ax.set_yticks(range(2),['absLRP','Raw attention'])
    target_name='negative' if ds=='sst2' and int(row.target)==0 else ('positive' if ds=='sst2' else TOPICS[int(row.target)])
    focus=pd.read_csv(EXP/'outputs/mosaics'/ds/row.mosaic_id/'focus.csv').set_index('method')
    show_focus=lambda method: f'{focus.loc[method,"focus"]:.3f}' if np.isfinite(focus.loc[method,'focus']) else 'undefined'
    fig.suptitle(f'R8 | {DATASETS[ds]["label"]}, n=1 shortest mosaic ({len(words)} words); target {target_name}\n'
        f'Focus: absLRP {show_focus("abslrp")}, raw attention {show_focus("raw_attention")}; chance {row.chance:.3f}',fontsize=11)
    fig.get_layout_engine().set(rect=(0,.045,1,.95))
    fig.text(.5,.008,'Box = target-class part. Prefix = part index. Each method / its own maximum absolute score. Selected by shortest length.',ha='center',fontsize=8)
    name='R8_mosaic_'+ds+('_preview' if sst2_only else '')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
    plotted=pd.DataFrame(plotted)
    for key in ['focus','chance','focus_minus_chance','target_probability']:plotted[key]=plotted.method.map(focus[key])
    plotted.to_csv(FIG/(name+'.csv'),index=False);manifest.append(dict(name=name,rows=len(plotted),mosaic_id=row.mosaic_id))
write_json(FIG/('FOCUS_SST2_PREVIEW_MANIFEST.json' if sst2_only else 'FOCUS_FIGURE_MANIFEST.json'),dict(figures=manifest,visually_inspected=False))
