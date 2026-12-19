"""Draw side-by-side RFEM diagnostics from saved experiment outputs only."""
from pathlib import Path
import ast, csv, json, re, string, textwrap, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OURS = ROOT/'01_our_rfem/outputs/ours_20261019T113925_919912Z/figures/trdp1_style'
MEGHNA = ROOT/'02_meghna_rfem/outputs/meghna_20261019T120943_277132Z/figures/trdp1_style'
OUT = HERE/'images'
OUT.mkdir(exist_ok=True)
source=(ROOT/'01_our_rfem/source/rfem_pipeline.py').read_text(encoding='utf-8-sig')
for node in ast.parse(source).body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='sentences' for t in node.targets):
        SENTENCES=ast.literal_eval(node.value)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,
                     'axes.labelsize':11,'savefig.facecolor':'white'})
COLORS=['#4472C4','#2E8B57']
NAMES=['Our RFEM (K = 0)',"Meghna's RFEM (threshold multiplier = 0)"]
checks=[]

def matrix(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f))
    labels=[re.sub(r'^\d+:','',t) for t in rows[0][1:]]
    return np.array([r[1:] for r in rows[1:]],dtype=float),labels

def vector(path):
    return pd.read_csv(path).iloc[:,1].to_numpy(dtype=float)

def word_scores(tokens,values):
    groups=[]
    for j,t in enumerate(tokens):
        if t in ('[CLS]','[SEP]','[PAD]') or all(c in string.punctuation for c in t):
            continue
        if t.startswith('##') and groups and groups[-1][1][-1]==j-1:
            groups[-1][0]+=t[2:];groups[-1][1].append(j)
        else:
            groups.append([t,[j]])
    return [g[0] for g in groups],np.array([values[g[1]].sum() for g in groups])

def load(sid):
    op,mp=OURS/sid,MEGHNA/sid
    z=np.load(op/f'{sid}_matrices.npz',allow_pickle=False)
    toks=z['tokens'].tolist();T=len(toks)
    J,mt=matrix(mp/f'{sid}_MEGHNA_step1_final_product_h1.csv');assert mt==toks
    B,mt=matrix(mp/f'{sid}_MEGHNA_step2_mask_h1.csv');assert mt==toks
    M,mt=matrix(mp/f'{sid}_MEGHNA_step3_normalised_map.csv');assert mt==toks
    ar,mt=matrix(mp/f'{sid}_MEGHNA_step1_Araw_h1_L2.csv');assert mt==toks
    o=z['per_head_rollout']; ob=z['masks_K0.0']; F=z['F_K0.0']
    assert np.array_equal(ob,(o>=o.mean(axis=(1,2),keepdims=True)).astype(ob.dtype))
    # CSV values retain 10 significant digits; classification of entries is checked against the saved binary mask.
    assert np.array_equal(B,(J>J[1:-1,1:-1].mean()).astype(float))
    assert np.allclose(F,(z['head_weights'][:,None,None]*ob).sum(0),atol=2e-6)
    ov=F[0];mv=vector(mp/f'{sid}_MEGHNA_step4_cls_full_bar.csv')
    assert np.allclose(mv,M[0],atol=1e-8)
    ow,os=word_scores(toks,ov);mw,ms=word_scores(toks,mv);assert ow==mw
    checks.append({'sentence':sid,'tokens':T,'our_mask_matches_threshold':True,
        'meghna_mask_matches_content_mean':True,'our_aggregation_matches_saved':True,
        'meghna_readout_matches_saved':True,'our_head1_threshold':float(o[0].mean()),
        'meghna_head1_threshold_native':float(J[1:-1,1:-1].mean())})
    return dict(tokens=toks,raw=[z['attention'][0,0],ar],
        rollout=[o[0],J/(2**11)],binary=[ob[0],B],
        aggregate=[F/F.max(),M],scores=[os,ms],words=ow,
        thresholds=[float(o[0].mean()),float(J[1:-1,1:-1].mean())],
        kept=[int(ob[0].sum()),int(B.sum())],T=T)

STAGES=['raw','rollout','binary','aggregate','scores']
LABELS={
 'raw':['1  Starting attention | layer 1, head 1','1  Starting attention | layer 2, head 1'],
 'rollout':['2  Per-head rollout | head 1, layers 1-12', '2  Per-head product | head 1, layers 2-12'],
 'binary':['3  Binary K-sigma filter | head 1','3  Binary content-mean filter | head 1'],
 'aggregate':['4  Weighted sum | all 12 heads','4  Weighted sum and max scaling | all 12 heads'],
 'scores':['5  Final word scores | summed WordPieces','5  Final word scores | summed WordPieces']}

def draw(ax,d,stage,col,small=False):
    color=COLORS[col]
    ax.set_title(LABELS[stage][col],color=color,fontweight='bold',pad=13,fontsize=12 if small else 15)
    if stage=='scores':
        vals=d['scores'][col];relative=vals/vals.max() if vals.max()>0 else vals.copy()
        y=np.arange(len(vals));ax.barh(y,relative,color=color,height=.66)
        ax.set_yticks(y,d['words'],fontsize=9 if small else 12);ax.invert_yaxis()
        for yi,(r,v) in enumerate(zip(relative,vals)):
            ax.text(r+.025,yi,'0' if v==0 else f'{r:.2f}',va='center',fontsize=8 if small else 11,
                    fontweight='bold' if r==1 else 'normal')
        ax.set_xlim(0,1.20);ax.set_xticks([0,.25,.5,.75,1]);ax.set_xlabel('Word score / largest word score in this method')
        ax.grid(axis='x',alpha=.22);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        return
    a=d[stage][col]
    vmax=1 if stage in ['binary','aggregate'] else max(float(x.max()) for x in d[stage])
    cmap=ListedColormap(['white',color]) if stage=='binary' else ('Blues' if col==0 else 'Greens')
    im=ax.imshow(a,vmin=0,vmax=vmax,cmap=cmap,interpolation='nearest',aspect='equal')
    T=d['T'];ax.set_xticks(range(T),d['tokens'],rotation=55,ha='right',fontsize=7 if small else 9)
    ax.set_yticks(range(T),d['tokens'],fontsize=7 if small else 9)
    for axis in (ax.xaxis,ax.yaxis):
        for tick in axis.get_ticklabels():
            if tick.get_text() in ('[CLS]','[SEP]'):
                tick.set_color('#B03A2E');tick.set_fontweight('bold')
    ax.set_xlabel('Key token j (attended to)');ax.set_ylabel('Query token i')
    # Mark the readout row without removing special-token rows/columns.
    ax.axhline(.5,color='#E09C24',linewidth=1.3)
    cb=ax.figure.colorbar(im,ax=ax,fraction=.035,pad=.025,shrink=.83)
    cb.ax.tick_params(labelsize=8 if small else 10)
    if stage=='binary':
        cb.set_ticks([0,1]);cb.set_label('Binary mask',fontsize=9)
        note=(f'Threshold = {d["thresholds"][col]:.5f}; {d["kept"][col]}/{T*T} entries survive')
    elif stage=='rollout':
        cb.set_label('Rollout value (common scale)',fontsize=9)
        note='Newest layer on the left; row-normalised' if col==0 else 'Newest layer on the right; displayed as J / 2^11'
    elif stage=='aggregate':
        cb.set_label('Map value / method maximum',fontsize=9)
        note='F / max(F), for display only' if col==0 else 'Saved normalised M; M([CLS], [CLS]) = 0'
    else:
        cb.set_label('Attention probability (common scale)',fontsize=9)
        note='First processed layer; rows sum to 1'
    ax.text(.5,-.30,note,ha='center',va='top',transform=ax.transAxes,fontsize=8 if small else 10,color='#444444')
    if not small and T<=20:
        for i in range(T):
            for j in range(T):
                v=a[i,j]
                label=str(int(v)) if stage=='binary' else f'{v:.2f}'
                ax.text(j,i,label,ha='center',va='center',fontsize=5.8 if T>16 else 6.5,
                        color='white' if v>vmax*.58 else '#222222')

for sid,text,gold in SENTENCES:
    d=load(sid)
    fig,axes=plt.subplots(5,2,figsize=(16,29),facecolor='white')
    fig.subplots_adjust(left=.09,right=.94,top=.93,bottom=.055,hspace=.70,wspace=.38)
    fig.suptitle(f'{sid} | RFEM pipeline: ours and Meghna\'s',fontsize=23,fontweight='bold',y=.99,color='#17263D')
    fig.text(.5,.971,'\n'.join(textwrap.wrap(text,105)),ha='center',va='top',fontsize=13)
    for col in range(2):
        fig.text(.28 if col==0 else .73,.944,NAMES[col],ha='center',fontsize=15,fontweight='bold',color=COLORS[col])
        for row,stage in enumerate(STAGES):draw(axes[row,col],d,stage,col,small=True)
    fig.text(.5,.021,'Saved S1-S10 demonstration results only; no model inference rerun.\n'
        'Matrices retain special tokens (red labels); the top matrix row is [CLS].\n'
        'Starting attention and rollout use shared scales. Aggregated maps and word bars use per-method maxima.\n'
        'Only word-score bars exclude special tokens and punctuation; both methods use binary filtering.',
        ha='center',va='center',fontsize=10,color='#444444',linespacing=1.6)
    fig.savefig(OUT/f'{sid}_RFEM_pipeline_comparison.png',dpi=180);plt.close(fig)
    if sid in ['S1','S9']:
        for stage in STAGES:
            fig,axes=plt.subplots(1,2,figsize=(17,8),facecolor='white')
            fig.subplots_adjust(left=.09,right=.94,top=.76,bottom=.25,wspace=.37)
            fig.suptitle(f'{sid} | {stage.capitalize()} comparison',fontsize=23,fontweight='bold',y=.98,color='#17263D')
            fig.text(.5,.923,'\n'.join(textwrap.wrap(text,110)),ha='center',va='top',fontsize=13)
            for col in range(2):
                fig.text(.28 if col==0 else .73,.827,NAMES[col],ha='center',fontsize=15,fontweight='bold',color=COLORS[col])
                draw(axes[col],d,stage,col)
            foot={'raw':'The first processed layer differs: layer 1 in ours; layer 2 in Meghna\'s. Same colour limits; head 1 only.',
                'rollout':'Meghna\'s saved product is divided by 2^11 for comparable display. This positive scale does not change its binary mask. Head 1 only.',
                'binary':'Ours: full-matrix mean, >= threshold. Meghna: content-block mean, > threshold. Special-token entries remain visible.',
                'aggregate':'Both panels show all-head weighted maps on a 0-1 display scale. Our division by max(F) is for display only; Meghna scales in code.',
                'scores':'WordPiece scores are summed into words, then divided by each method\'s largest word score. Scores are not probabilities.'}[stage]
            fig.text(.5,.045,'\n'.join(textwrap.wrap(foot,142))+'\nGenerated from saved outputs; no model or experiment rerun.',ha='center',va='center',fontsize=11,color='#444444',linespacing=1.7)
            fig.savefig(OUT/f'{sid}_{STAGES.index(stage)+1:02d}_{stage}_side_by_side.png',dpi=200);plt.close(fig)

(HERE/'validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
readme='''RFEM comparison images

Sources:
- 01_our_rfem/outputs/ours_20261019T113925_919912Z
- 02_meghna_rfem/outputs/meghna_20261019T120943_277132Z

Each S1-S10 overview contains five stages, ours on the left and Meghna on the right.
S1 and S9 also have five separate landscape images for presentation use.
Raw attention and per-head products show head 1 only. Aggregation and word scores use all 12 heads.
Our main setting is K=0. Meghna's self.sigma multiplier is 0; filtering remains active.
Our first layer is BERT layer 1; Meghna's first layer is BERT layer 2.
For rollout display, Meghna's product is divided by 2^11; both panels then share limits.
Aggregated maps are divided by each method's matrix maximum for display. Meghna also zeros the CLS self-entry in her code.
Word scores sum contiguous WordPieces and omit punctuation/special tokens, then divide by each method's largest word score.
Special tokens remain visible in the matrices and are included in our threshold statistics; Meghna uses a content-block threshold.
All data are saved demonstration results; these are illustrations, not the full validation statistics.
No model inference, experiment rerun, implementation edit, or presentation PDF edit was performed.
'''
(HERE/'README.txt').write_text(readme,encoding='utf-8')
with zipfile.ZipFile(HERE/'RFEM_side_by_side_images.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.glob('*.png')):z.write(f,'images/'+f.name)
    z.write(HERE/'README.txt','README.txt')
print('Generated',len(list(OUT.glob('*.png'))),'images; all saved-data checks passed.')
print('Output:',HERE)
