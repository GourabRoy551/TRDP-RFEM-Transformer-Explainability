"""CPU worked examples only. Read old maps; do not rerun baseline methods."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'abslrp_bert'
import os
original_hf=os.environ.get('HF_HOME',str(Path(os.environ.get('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'huggingface'))
os.environ['HF_HUB_CACHE']=os.environ.get('HF_HUB_CACHE',os.environ.get('HUGGINGFACE_HUB_CACHE',str(Path(original_hf)/'hub')))
for key,rel in [('TMP','tmp'),('TEMP','tmp'),('MPLCONFIGDIR','tmp/matplotlib'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','cache/torch')]:
    (EXP/rel).mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(EXP/rel)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
from bert_abslrp import BertAbsLRP
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
OUT=EXP/'outputs/examples'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def old_maps(ds,did,ns,tokens,groups):
    sources=[]
    def read_csv(p): sources.append(p); return pd.read_csv(p,encoding='utf-8-sig')
    def cls_bar(p):
        f=read_csv(p)
        assert [str(t).split(':',1)[1] for t in f.iloc[:,0]]==tokens
        return f.iloc[:,1].to_numpy(float)
    demo_path=S1_DIR/'outputs'/ds/'C_demo_token_scores.parquet'
    sources.append(demo_path)
    d=pd.read_parquet(demo_path).query('demo_id == @did').sort_values('position')
    assert d.token.tolist()==tokens
    group=ns['group_scores']
    if ds=='sst2':
        ours=SAVED_RUNS[ds]['ours'].parent/'figures/trdp1_style/S9'
        meg=SAVED_RUNS[ds]['meghna'].parent/'figures/trdp1_style/S9'
        path=ours/'S9_matrices.npz';sources.append(path)
        with np.load(path,allow_pickle=False) as z:
            assert z['tokens'].tolist()==tokens
            raw=z['attention'][11].mean(0)[0]
            scores={'rfem_K0.0':group(z['F_K0.0'][0],groups),
                    'raw_attention':group(raw,groups),
                    'attention_rollout':group(cls_bar(ours/'S9_M2_rollout_cls_bar.csv'),groups),
                    'meghna_rfem':group(cls_bar(meg/'S9_MEGHNA_step4_cls_full_bar.csv'),groups)}
        assert np.allclose(raw,d.raw_attention.to_numpy(),atol=1e-6,rtol=0)
        assert [round(x,3) for x in scores['rfem_K0.0']]==[.530,0,.445,0,0,0,.290,0,.530,0,.346,.445]
    else:
        ours=SAVED_RUNS[ds]['ours'].parent/'demos/D1_diagnostics.csv'
        meg=SAVED_RUNS[ds]['meghna'].parent/'demos/D1_diagnostics.csv'
        diagnostics=pd.concat([read_csv(ours),read_csv(meg).query("method == 'meghna_rfem'")])
        scores={m:np.array(diagnostics.loc[diagnostics.method==m,'group_scores'].iloc[0].split(),float)
                for m in ['raw_attention','attention_rollout','rfem_K0.0','meghna_rfem']}
        assert np.allclose(group(d.raw_attention.to_numpy(),groups),scores['raw_attention'],atol=1e-6,rtol=0)
    scores['norm_weighted']=group(d.norm_weighted.to_numpy(),groups)
    pilot=AGN/'04_kernel_shap/outputs/pilot'/ds/'pilot_rows.csv'
    p=read_csv(pilot)
    sid='S9' if ds=='sst2' else 'ag_test_000497'
    ks=p[(p.sentence_id==sid)&(p.seed==0)&(p.budget_name=='default')].iloc[0]
    assert ks.budget==2*ks.M+2048
    assert [w.strip() for w in ks.words.split('|')]==[g['word'] for g in groups]
    scores['kernel_shap']=np.array(ks.phi.split(),float)
    for score in scores.values(): assert len(score)==len(groups) and np.isfinite(score).all()
    return scores, sources


status=dict(step=3,state='running',device='cpu',env=ENV,examples={})
json_save=lambda p,obj: p.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
try:
    for DS,DID in [('sst2','S9'),('agnews','D1')]:
        ns=dict(globals())
        setup=EXP/'code/abslrp_setup.py'
        exec(compile(setup.read_text(encoding='utf-8'),str(setup),'exec'),ns)
        model,tokenizer=ns['model'],ns['tokenizer']
        if DID=='S9':
            text=next(t for sid,t,_ in ns['source_assignment']('sentences') if sid=='S9')
        else:
            demo=load_demos('agnews').set_index('demo_id').loc['D1']
            assert demo.sentence_id=='ag_test_000497'
            text=demo.text
        inputs=tokenizer(text,return_tensors='pt')
        tokens=tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        groups=ns['word_groups'](tokens)
        words=[g['word'] for g in groups]
        explainer=BertAbsLRP(model)
        result=explainer.explain(inputs)
        with torch.no_grad(): hf=model(**inputs)
        assert float((hf.logits-result['logits']).abs().max())<=1e-5
        old,sources=old_maps(DS,DID,ns,tokens,groups)
        raw_new=ns['group_scores'](result['attentions'][-1,0].mean(0)[0],groups)
        raw_error=float(np.max(np.abs(raw_new-old['raw_attention'])))
        assert raw_error<1e-6,raw_error
        scores={**old,**{m:ns['group_scores'](s,groups) for m,s in result['scores'].items()}}
        folder=OUT/DID
        folder.mkdir(parents=True,exist_ok=True)
        arrays={'attentions':result['attentions'].cpu().numpy(),'logits':result['logits'].cpu().numpy()}
        for start,data in result['relevance'].items():
            for key,value in data.items(): arrays[start+'__'+key]=value.cpu().numpy()
        for method,value in result['scores'].items(): arrays['token_scores__'+method]=value.cpu().numpy()
        np.savez_compressed(folder/'intermediate_relevance.npz',**arrays)
        saved=np.load(folder/'intermediate_relevance.npz',allow_pickle=False)
        for key,value in arrays.items(): assert np.array_equal(saved[key],value),key
        score_rows=[]
        top={}
        for method,score in scores.items():
            assert np.isfinite(score).all()
            top_indices=np.flatnonzero(np.isclose(score,score.max(),atol=1e-12,rtol=0))
            top[method]=dict(words=[words[j] for j in top_indices],score=float(score.max()),
                             most_negative_word=words[int(score.argmin())],min_score=float(score.min()))
            scale=float(np.max(np.abs(score)))
            for j,(word,value) in enumerate(zip(words,score)):
                score_rows.append(dict(method=method,word_index=j,word=word,score=float(value),
                                       display_score=float(value/scale) if scale else 0.,top=j in top_indices))
        # Random control is five permutations, not an attribution map. Retain
        # the actual orders; never invent one numerical score map for it.
        rng=np.random.default_rng([ns['SEED'],ns['sentence_seed'](DID),2])
        random_rows=[]
        for draw in range(ns['RANDOM_CONTROL_DRAWS']):
            for rank,j in enumerate(rng.permutation(len(words))):
                random_rows.append(dict(draw=draw,rank=rank,word_index=int(j),word=words[j]))
        pd.DataFrame(random_rows).to_csv(folder/'random_control_orders.csv',index=False)
        pd.DataFrame(score_rows).to_csv(folder/'word_scores.csv',index=False)
        token_rows=[];layer_rows=[];branch_rows=[];head_rows=[]
        token_labels=token_group_labels(tokens,ns['word_groups'],ns['is_punctuation_token'])
        for position,token in enumerate(tokens):
            row=dict(position=position,token=token,group=token_labels[position])
            row.update({m:float(v[position]) for m,v in result['scores'].items()})
            token_rows.append(row)
        for start,data in result['relevance'].items():
            for layer in range(13):
                for position,token in enumerate(tokens):
                    layer_rows.append(dict(start=start,layer=layer,position=position,token=token,
                                           relevance=float(data['hidden'][layer,0,position].sum())))
            for layer in range(12):
                for kind in ['attention','ffn']:
                    masses=data['residual_'+kind+'_raw'][layer,0].abs().sum((-1,-2))
                    total=float(masses.sum())
                    branch_rows.append(dict(start=start,layer=layer+1,residual=kind,
                                            branch_mass=float(masses[0]),skip_mass=float(masses[1]),
                                            branch_share=float(masses[0])/total if total else None,
                                            skip_share=float(masses[1])/total if total else None))
                pm=data['probability_raw'][layer,0].abs().sum((-1,-2))
                vm=data['value_raw'][layer,0].abs().sum((-1,-2))
                for head in range(12):
                    head_rows.append(dict(start=start,layer=layer+1,head=head+1,
                                          probability_raw_mass=float(pm[head]),value_raw_mass=float(vm[head])))
        pd.DataFrame(token_rows).to_csv(folder/'token_scores.csv',index=False)
        pd.DataFrame(layer_rows).to_csv(folder/'hidden_relevance.csv',index=False)
        pd.DataFrame(branch_rows).to_csv(folder/'residual_shares.csv',index=False)
        pd.DataFrame(head_rows).to_csv(folder/'head_masses.csv',index=False)
        pd.DataFrame([dict(start=start,**r) for start,rows in result['audits'].items() for r in rows]).to_csv(folder/'normalization_audit.csv',index=False)
        prediction=int(result['target']);prob=float(result['logits'].softmax(-1)[0,prediction])
        meta=dict(dataset=DS,demo_id=DID,text=text,tokens=tokens,words=words,n_tokens=len(tokens),n_words=len(words),
                  target=prediction,predicted_class=ns['CLASS_NAMES'][prediction],probability=prob,top_words=top,
                  raw_attention_saved_max_error=raw_error,random_control='five permutations; no attribution map',
                  model=ns['MODEL_NAME'],model_revision=ns['MODEL_REVISION'],
                  saved_score_sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  new_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),EXP/'code/bert_abslrp.py',EXP/'code/primitive_rules.py']})
        json_save(folder/'metadata.json',meta)
        status['examples'][DID]=meta
        print(DID,meta['predicted_class'],prob,'words',len(words),'TOP',json.dumps(top),flush=True)
        del result,explainer,model,ns,hf,arrays,saved
    status.update(state='complete',complete=True,finished_utc=datetime.now(timezone.utc).isoformat())
except Exception as exc:
    status.update(state='failed',complete=False,error=repr(exc))
    raise
finally:
    json_save(OUT/'STEP3_EXAMPLES_STATUS.json',status)
