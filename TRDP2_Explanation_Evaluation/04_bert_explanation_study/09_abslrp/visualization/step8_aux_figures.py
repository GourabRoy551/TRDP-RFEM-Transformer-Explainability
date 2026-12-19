"""Final R7 and V7 from saved example evaluations and the specified method."""
from experiment_common import *
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
FIG=EXP/'figures';flow_only='--flow-only' in sys.argv
manifest=json.loads((FIG/'AUX_FIGURE_MANIFEST.json').read_text())['figures'] if flow_only else []
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
for ds,did in ([] if flow_only else [('sst2','S9'),('agnews','D1')]):
    folder=EXP/'outputs/examples'/did
    curves=pd.read_parquet(folder/'curves_all.parquet');per=pd.read_csv(folder/'per_sentence_all.csv').set_index('method')
    fig,axes=plt.subplots(5,2,figsize=(14,14),sharex=True,sharey=True,layout='constrained');rows=[]
    for ax,method in zip(axes.flat,METHOD_ORDER):
        cur=curves[(curves.method==method)&(curves.direction=='deletion_morf')]
        orders=[o for o in cur.order_id.unique() if o.startswith(('random_ties','permutation'))]
        cur=cur[cur.order_id.isin(orders)] if orders else cur[cur.order_id=='position_ties']
        averaged=cur.groupby('q').probability.mean();dauc=float(per.loc[method,'dauc'])
        ax.plot(averaged.index,averaged.values,color=COLORS[method],marker='o',ms=3,lw=1.5)
        for j,(q,p) in enumerate(averaged.items()):
            ax.annotate(f'{p:.2f}',(q,p),xytext=(0,5 if j%2==0 else -12),textcoords='offset points',ha='center',fontsize=6)
            rows.append(dict(dataset=ds,demo_id=did,method=method,q=float(q),probability=float(p),dauc=dauc))
        ax.set_title(f'{LABELS[method]} | DAUC {dauc:.3f}',loc='left',fontsize=10,color=COLORS[method])
        ax.set_xlim(-.025,1.025);ax.set_ylim(-.12,1.15);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'R7 | {DATASETS[ds]["label"]}, n=1 ({did}); deletion most relevant first',fontsize=15)
    fig.supxlabel('Fraction of word groups replaced by [MASK]');fig.supylabel('Original predicted-class probability')
    fig.savefig(FIG/f'R7_{did}.pdf',bbox_inches='tight');fig.savefig(FIG/f'R7_{did}.png',dpi=200,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(rows).to_csv(FIG/f'R7_{did}.csv',index=False);manifest.append(dict(name='R7_'+did,rows=len(rows)))

fig,ax=plt.subplots(figsize=(7,8.2));ax.set_xlim(0,10);ax.set_ylim(0,13);ax.axis('off')
boxes=[('LN2',5,11.7,'Undo output LayerNorm\nmean/variance detached'),
       ('split_ffn',5,10.5,'Residual split: FFN output + u\nnormalize each returned input'),
       ('ffn',5,9.2,'FFN backward\nLinear out -> GELU -> Linear in'),
       ('merge_u',5,8.0,'Add FFN and skip relevance at u'),
       ('LN1',5,6.9,'Undo attention LayerNorm\nmean/variance detached'),
       ('split_att',5,5.8,'Residual split: attention output + h'),
       ('attn',5,4.5,'Attention backward\nOutput projection -> merge heads\n-> probs x V'),
       ('qk',5,3.1,'Softmax -> QK transpose; V path\nSoftmax max / denominator detached'),
       ('merge_h',5,1.5,'Stack Q/K/V relevance\n-> joint projection rule\nAdd attention + skip at h')]
locations={}
for name,x,y,label in boxes:
    height=.85 if name not in ['attn','qk','merge_h'] else 1.0
    box=FancyBboxPatch((x-2.7,y-height/2),5.4,height,boxstyle='round,pad=.1',facecolor='#ECF1F8',edgecolor='#1F3864',lw=1.2)
    ax.add_patch(box);ax.text(x,y,label,ha='center',va='center',fontsize=9.5);locations[name]=(x,y,height)
for a,b in zip(boxes,boxes[1:]):
    x1,y1,h1=locations[a[0]];x2,y2,h2=locations[b[0]]
    ax.add_patch(FancyArrowPatch((x1,y1-h1/2-.1),(x2,y2+h2/2+.1),arrowstyle='->',mutation_scale=12,color='#1F3864'))
for source,dest,side,label in [('split_ffn','merge_u',8.9,'u skip'),('split_att','merge_h',1.1,'h skip')]:
    _,ys,_=locations[source];_,yd,_=locations[dest]
    xedge=7.8 if side>5 else 2.2
    ax.plot([xedge,side,side,xedge],[ys,ys,yd,yd],color='#777777',lw=1.4)
    ax.annotate('',xy=(xedge,yd),xytext=(side,yd),arrowprops=dict(arrowstyle='->',color='#777777'))
    ax.text(side, (ys+yd)/2,label,ha='center',va='center',rotation=90,backgroundcolor='white',fontsize=9)
fig.suptitle('V7 | SST-2 / AG News BERT\nOne of 12 layers, backward flow',fontsize=12)
fig.text(.5,.04,r'$z=f(x;\theta),\quad z_a=f(|x|;|\theta|),\quad \hat R=R_z/(|z|+10^{-9})$'+'\n'+
         r'$R_{x_i}=x_i\,\nabla_{x_i}\langle z+z_a,\hat R\rangle,\qquad R_{x_i}\leftarrow R_{x_i}/(\sum |R_{x_i}|+10^{-9})$',
         ha='center',fontsize=9)
fig.subplots_adjust(top=.94,bottom=.11)
fig.savefig(FIG/'V7_backward_flow.pdf',bbox_inches='tight');fig.savefig(FIG/'V7_backward_flow.png',dpi=200,bbox_inches='tight');plt.close(fig)
pd.DataFrame([dict(operation=name,x=x,y=y,label=label) for name,x,y,label in boxes]).to_csv(FIG/'V7_backward_flow.csv',index=False)
manifest=[r for r in manifest if r['name']!='V7_backward_flow']+[dict(name='V7_backward_flow',rows=len(boxes))]
write_json(FIG/'AUX_FIGURE_MANIFEST.json',dict(figures=manifest,visually_inspected=False))
