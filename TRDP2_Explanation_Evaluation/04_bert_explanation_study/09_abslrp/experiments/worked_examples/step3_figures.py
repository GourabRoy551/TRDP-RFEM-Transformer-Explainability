"""Draft V1/V2/V5/R6, using only saved Step 3 examples. No model execution."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'abslrp_bert'
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(EXP/'tmp/matplotlib')
os.environ['TMP']=os.environ['TEMP']=str(EXP/'tmp')
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
FIG=EXP/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
                     'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':10,'pdf.fonttype':42})
COLORS={'abslrp':'#0072B2','abslrp_target':'#56B4E9','grad_x_input':'#CC79A7',
        'kernel_shap':'#1B9E9E','norm_weighted':'#D2691E','raw_attention':'#A03C96',
        'meghna_rfem':'#2E8B57','attention_rollout':'#C98A00','rfem_K0.0':'#4472C4','random_control':'#8C8C8C'}
LABELS={'abslrp':'absLRP (contrast)','abslrp_target':'absLRP target only','grad_x_input':'Gradient x Input',
        'kernel_shap':'Kernel SHAP','norm_weighted':'Norm-weighted attention','raw_attention':'Raw attention',
        'meghna_rfem':"Meghna's RFEM",'attention_rollout':'Standard rollout','rfem_K0.0':'Our RFEM (K=0)',
        'random_control':'Random words'}
ORDER=list(LABELS)
manifest=[]


def save(fig,name,rows,source):
    if '--final' in sys.argv:
        name=name.replace('_draft','')
        for artist in fig.findobj(matplotlib.text.Text): artist.set_text(artist.get_text().replace(' draft',''))
    table=pd.DataFrame(rows)
    table.to_csv(FIG/(name+'.csv'),index=False)
    saved=pd.read_csv(FIG/(name+'.csv'))
    assert len(saved)==len(table)
    for col in table.select_dtypes(include='number').columns:
        assert np.allclose(saved[col],table[col],rtol=1e-12,atol=1e-12,equal_nan=True),col
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
    manifest.append(dict(name=name,plotted_rows=len(table),source=source))


def annotate(ax,values,color_values,fmt='.2f',size=9):
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j,i,format(float(values[i,j]),fmt),ha='center',va='center',fontsize=size,
                    color='white' if abs(color_values[i,j])>.58 else '#17263D')


for DID in ['S9','D1']:
    folder=EXP/'outputs/examples'/DID
    meta=json.loads((folder/'metadata.json').read_text())
    z=np.load(folder/'intermediate_relevance.npz',allow_pickle=False)
    scores=pd.read_csv(folder/'word_scores.csv')
    tokens=meta['tokens'];nt=len(tokens);ds=meta['dataset'];dataset=DATASETS[ds]['label']
    # V1: signed native relevance, layer-scaled colors avoid hiding the collapse.
    matrix=z['contrast__hidden'][:,0].sum(-1).T
    scale=np.max(np.abs(matrix),axis=0,keepdims=True)
    colors=np.divide(matrix,scale,out=np.zeros_like(matrix),where=scale!=0)
    fig,ax=plt.subplots(figsize=(11,max(6,nt*.34)),layout='constrained')
    im=ax.imshow(colors,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
    annotate(ax,matrix*1e6,colors,fmt='.2g',size=8.5)
    ax.set_xticks(range(13),['0 (emb)']+list(map(str,range(1,13))))
    ax.set_yticks(range(nt),[f'{i}: {t}' for i,t in enumerate(tokens)])
    ax.set_xlabel('Hidden state layer (read backward from 12 to 0)')
    ax.set_title(f'V1 draft | {dataset}, n=1 ({DID}) | signed contrast relevance',pad=13)
    fig.colorbar(im,ax=ax,shrink=.65,label='Within-layer relative magnitude (zero centered)')
    fig.get_layout_engine().set(rect=(0,.055,1,1))
    fig.text(.5,.012,'Cell numbers: raw hidden-dimension sum x 10^6. Colors divide each layer by its own max |R|.\n'
             'Only [CLS] remains at layer 12 because the classifier reads [CLS]; this is structural.',ha='center',fontsize=9)
    rows=[dict(dataset=ds,demo_id=DID,layer=l,position=i,token=tokens[i],raw_relevance=float(matrix[i,l]),
               annotated_micro_relevance=float(matrix[i,l]*1e6),color_value=float(colors[i,l]),
               layer_color_scale=float(scale[0,l])) for i in range(nt) for l in range(13)]
    save(fig,f'V1_{DID}_draft',rows,f'outputs/examples/{DID}/intermediate_relevance.npz:contrast__hidden')
    # R6: nine score maps plus an explicit no-map row for the random control.
    n=len(meta['words']);chunks=[list(range(i,min(i+12,n))) for i in range(0,n,12)]
    fig,axes=plt.subplots(len(chunks),1,figsize=(11,5.6*len(chunks)),squeeze=False,layout='constrained')
    rows=[]
    allvals=np.stack([scores[scores.method==m].sort_values('word_index').display_score.to_numpy() for m in ORDER[:-1]])
    for pi,idx in enumerate(chunks):
        ax=axes[pi,0];panel=allvals[:,idx]
        ax.imshow(panel,cmap='RdBu',vmin=-1,vmax=1,aspect='auto',extent=(-.5,len(idx)-.5,8.5,-.5))
        annotate(ax,panel,panel,size=10)
        ax.set_ylim(9.5,-.5)
        ax.add_patch(Rectangle((-.5,8.5),len(idx),1,facecolor='#EEEEEE',edgecolor='white'))
        ax.text((len(idx)-1)/2,9,'Five seeded random orders; no attribution scores',ha='center',va='center',fontsize=9,color='#555555')
        for mi,m in enumerate(ORDER[:-1]):
            subset=scores[scores.method==m].sort_values('word_index')
            for local,j in enumerate(idx):
                row=subset.iloc[j]
                if bool(row.top): ax.add_patch(Rectangle((local-.48,mi-.46),.96,.92,fill=False,edgecolor='black',lw=1.5))
                rows.append(dict(dataset=ds,demo_id=DID,panel=pi,method=m,word_index=j,word=meta['words'][j],
                                 raw_score=float(row.score),display_score=float(row.display_score),top=bool(row.top)))
        ax.set_xticks(range(len(idx)),[f'{j+1}: {meta["words"][j]}' for j in idx],rotation=35,ha='right')
        ax.set_yticks(range(10),[LABELS[m] for m in ORDER])
        for label,m in zip(ax.get_yticklabels(),ORDER): label.set_color(COLORS[m])
        ax.set_title(f'Words {idx[0]+1}-{idx[-1]+1} of {n}',fontsize=10,loc='left')
    maxabs=float(scores[scores.method=='abslrp'].score.abs().max())
    fig.suptitle(f'R6 draft | {dataset}, n=1 ({DID}) | word scores, target: {meta["predicted_class"]}',fontsize=12,y=.998)
    fig.get_layout_engine().set(rect=(0,.045,1,.94))
    fig.text(.5,.008,f'Each score row / its own max |score|; this hides amplitude differences. absLRP raw max |score| = {maxabs:.3g}.\n'
             'Blue = positive; red = negative. Box = highest signed score. Random orders are saved separately.',ha='center',fontsize=9)
    save(fig,f'R6_{DID}_draft',rows,f'outputs/examples/{DID}/word_scores.csv')
    if DID!='S9': continue
    # V2 compares attention to the input states it actually addresses.
    fig,axes=plt.subplots(4,2,figsize=(14,12),layout='constrained')
    rows=[];xx=np.arange(nt)
    for row,l in enumerate([1,6,9,12]):
        attention=z['attentions'][l-1,0].mean(0)[0]
        rel=matrix[:,l-1]*1e6
        for col,vals in enumerate([attention,rel]):
            ax=axes[row,col]
            color=COLORS['raw_attention'] if col==0 else np.where(vals>=0,'#2166AC','#B2182B')
            ax.bar(xx,vals,color=color,width=.72)
            for j,val in enumerate(vals):
                ax.annotate(f'{val:.3f}' if col==0 else f'{val:.2g}',(j,float(val)),xytext=(0,3 if val>=0 else -3),
                            textcoords='offset points',ha='center',va='bottom' if val>=0 else 'top',fontsize=8)
            ax.axhline(0,color='#555555',lw=.6);ax.margins(y=.25)
            ax.set_xticks(xx,tokens,rotation=55,ha='right',fontsize=8)
            ax.set_title(f'Layer {l}: '+('mean [CLS] attention' if col==0 else f'relevance at addressed states h^({l-1})'),loc='left',fontsize=10)
            ax.set_ylabel('Attention weight' if col==0 else 'Signed relevance x 10^6')
            ax.spines[['top','right']].set_visible(False)
        for j in range(nt): rows.append(dict(dataset=ds,demo_id=DID,attention_layer=l,hidden_layer=l-1,position=j,
                                              token=tokens[j],attention=float(attention[j]),raw_relevance=float(matrix[j,l-1]),
                                              annotated_micro_relevance=float(rel[j])))
    fig.suptitle('V2 draft | SST-2, n=1 (S9) | attention weights and backward relevance',fontsize=13)
    fig.get_layout_engine().set(rect=(0,.035,1,.97))
    fig.text(.5,.008,'Separate y-axis scales and units. Attention A^(l) reads h^(l-1), so relevance is shown on those same states.\n'
             'Right panels include all backward paths, including residuals; they are not attention-branch-only contributions.',ha='center',fontsize=9)
    save(fig,'V2_S9_draft',rows,'outputs/examples/S9/intermediate_relevance.npz:attentions,contrast__hidden')
    # V5 retains target and others to reveal the tiny contrast residual.
    fig,axes=plt.subplots(3,1,figsize=(13,7.6),layout='constrained')
    rows=[]
    for ax,start in zip(axes,['target','others','contrast']):
        data=np.stack([z[start+'__'+key][0].sum(-1) for key in ['word','position','segment']])
        bound=float(abs(data).max()) or 1
        colors=data/bound
        ax.imshow(colors,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
        annotate(ax,data*(1e6 if start=='contrast' else 1),colors,fmt='.2g' if start=='contrast' else '.3f',size=9)
        ax.set_yticks(range(3),['Word t','Position p','Segment s'])
        ax.set_xticks(range(nt),tokens,rotation=40,ha='right',fontsize=9)
        ax.set_title({'target':'Target class (negative)','others':'Other class (positive)','contrast':'Target minus other (numbers x 10^6)'}[start],loc='left',fontsize=11)
        for ci,key in enumerate(['word','position','segment']):
            for j in range(nt): rows.append(dict(dataset=ds,demo_id=DID,start=start,component=key,position=j,token=tokens[j],
                                                  raw_relevance=float(data[ci,j]),color_value=float(colors[ci,j]),
                                                  annotated_value=float(data[ci,j]*(1e6 if start=='contrast' else 1))))
    fig.suptitle('V5 draft | SST-2, n=1 (S9) | embedding relevance split',fontsize=13)
    fig.get_layout_engine().set(rect=(0,.035,1,.97))
    fig.text(.5,.008,'Colors scaled within each panel. Component inputs are independently L1-normalized by the reference rule.\n'
             'These are signed sums over hidden dimensions, not percentages of the prediction.',ha='center',fontsize=9)
    save(fig,'V5_S9_draft',rows,'outputs/examples/S9/intermediate_relevance.npz:word,position,segment for all starts')
(FIG/('EXAMPLE_FIGURE_MANIFEST.json' if '--final' in sys.argv else 'STEP3_FIGURE_MANIFEST.json')).write_text(json.dumps(dict(figures=manifest,visually_inspected=False),indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
