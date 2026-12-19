"""Step 2 CPU correctness checks; saves evidence, never evaluates faithfulness."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'abslrp_bert'
import os
original_hf = os.environ.get('HF_HOME',str(Path(os.environ.get('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'huggingface'))
os.environ['HF_HUB_CACHE'] = os.environ.get('HF_HUB_CACHE',os.environ.get('HUGGINGFACE_HUB_CACHE',str(Path(original_hf)/'hub')))
for key,rel in [('TMP','tmp'),('TEMP','tmp'),('MPLCONFIGDIR','tmp/matplotlib'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','cache/torch')]:
    (EXP/rel).mkdir(parents=True,exist_ok=True)
    os.environ[key] = str(EXP/rel)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
from bert_abslrp import BertAbsLRP, qkv_linear
import primitive_rules as rules
ENV = gpu_guard.assert_rfem_env(require_cuda=False)
OUT = EXP/'outputs/checks/step2'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def save_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')


def unit_tests():
    rows=[]
    for seed in range(42,52):
        gen=torch.Generator().manual_seed(seed)
        def rand(*shape): return torch.randn(*shape,generator=gen,dtype=torch.float64)
        def verify(name,op,xs,params=(),constants=(),raw_expected=None):
            z=op(*xs,*params,*constants)
            incoming=rand(*z.shape)
            actual,raw=rules.propagate(op,xs,incoming,params,constants)
            expected=raw_expected(incoming/(z.abs()+rules.EPS))
            error=max(float((a-rules.normalize_sum(b)).abs().max()) for a,b in zip(actual,expected))
            raw_error=max(float((a-b).abs().max()) for a,b in zip(raw,expected))
            mass_error=max(float((a.flatten(1).abs().sum(-1)-1).abs().max()) for a in actual)
            assert error<=1e-6 and raw_error<=1e-6 and mass_error<=1e-6,(name,error,raw_error,mass_error)
            rows.append(dict(seed=seed,rule=name,max_error=error,raw_error=raw_error,normalization_error=mass_error))
        x,w,b=rand(2,3,5),rand(7,5),rand(7)
        verify('linear_closed_form',rules.linear,(x,),(w,b),raw_expected=lambda scale:(
            (2*(x.unsqueeze(-2)*w).clamp_min(0)*scale.unsqueeze(-1)).sum(-2),))
        a,b=rand(2,3,4),rand(2,4,5)
        verify('bilinear_float64',rules.attention_v_multiply,(a,b),raw_expected=lambda g:(
            a*(g@b.transpose(-1,-2)+a.sign()*(g@b.abs().transpose(-1,-2))),
            b*(a.transpose(-1,-2)@g+b.sign()*(a.abs().transpose(-1,-2)@g))))
        x=rand(2,3,5)
        z=rules.softmax_attention(x);za=rules.softmax_attention(x.abs())
        verify('softmax_detached_float64',rules.softmax_attention,(x,),raw_expected=lambda g:(x*(z+za*x.sign())*g,))
        w,b=rand(5),rand(5)
        sd=(x.var(-1,keepdim=True,unbiased=False)+1e-5).sqrt()
        sda=(x.abs().var(-1,keepdim=True,unbiased=False)+1e-5).sqrt()
        verify('layernorm_detached_float64',rules.layer_norm,(x,),(w,b),(1e-5,),
               raw_expected=lambda g:(x*(w/sd+x.sign()*w.abs()/sda)*g,))
        params=tuple(rand(*shape) for shape in [(7,5),(7,),(7,5),(7,),(7,5),(7,)])
        z=qkv_linear(x,*params);incoming=rand(*z.shape)
        actual=rules.propagate(qkv_linear,(x,),incoming,params)[0][0]
        wf=torch.cat(params[::2]);bf=torch.cat(params[1::2])
        # Stack ordering [B,T,3,H] is equivalent to one wide affine operation.
        fused=rules.propagate(rules.linear,(x,),incoming.flatten(-2),(wf,bf))[0][0]
        error=float((actual-fused).abs().max())
        assert error<=1e-6,error
        rows.append(dict(seed=seed,rule='qkv_joint_vs_fused',max_error=error,raw_error=0.,normalization_error=float(abs(actual.abs().sum(1).sum(1)[0]-1))))
    zero=torch.zeros(2,3,5,dtype=torch.float64)
    rz=rules.propagate(rules.residual_addition,(zero,zero),torch.ones_like(zero))[0]
    assert all(torch.equal(r,zero) for r in rz)
    pd.DataFrame(rows).to_csv(OUT/'rule_unit_tests.csv',index=False)
    return dict(cases=len(rows),max_error=max(r['max_error'] for r in rows),zero_input_stays_zero=True)


status=dict(step=2,state='running',device='cpu',env=ENV)
save_json('STATUS.json',status)
try:
    units=unit_tests()
    print('UNIT_TESTS',units,flush=True)
    forward_rows=[];gradient_rows=[];determinism_rows=[];audit_rows=[]
    step0=json.loads((EXP/'outputs/checks/step0_environment.json').read_text(encoding='utf-8'))
    special=[('S9',step0['examples']['S9']['text']),('D1',step0['examples']['D1']['text'])]
    texts=special+[(r.sentence_id,r.text) for ds in ('sst2','agnews') for r in load_texts(ds).head(20).itertuples()]
    for DS in ('sst2','agnews'):
        ns=dict(globals())
        setup=EXP/'code/abslrp_setup.py'
        exec(compile(setup.read_text(encoding='utf-8'),str(setup),'exec'),ns)
        model,tokenizer=ns['model'],ns['tokenizer']
        # Transformers 5 installs its own output-capture hooks lazily. Establish
        # that native baseline before checking that our explainer adds none.
        with torch.no_grad():
            model(**tokenizer(special[0][1],return_tensors='pt'),output_hidden_states=True)
        def hook_snapshot():
            return {name:tuple(tuple(hooks.items()) for hooks in
                               (module._forward_hooks,module._forward_pre_hooks,module._backward_hooks))
                    for name,module in model.named_modules()}
        native_hooks=hook_snapshot()
        explainer=BertAbsLRP(model)
        assert len(model.bert.encoder.layer)==12
        assert len([m for m in model.modules() if isinstance(m,torch.nn.LayerNorm)])==25
        model_before={n:p._version for n,p in model.named_parameters()}
        for sid,text in texts:
            inputs=tokenizer(text,return_tensors='pt')
            with torch.no_grad():
                hf=model(**inputs,output_hidden_states=True)
                logits,tape=explainer.forward(inputs)
            error=float((hf.logits-logits).abs().max())
            hidden_error=max(float((a-b).abs().max()) for a,b in zip(hf.hidden_states,tape['hidden']))
            attention_error=float((torch.stack(hf.attentions)-torch.stack([c['probabilities'] for c in tape['layers']])).abs().max())
            assert error<=1e-5,(DS,sid,error)
            forward_rows.append(dict(model=DS,sentence_id=sid,n_tokens=inputs['input_ids'].numel(),
                                     logits_error=error,hidden_error=hidden_error,attention_error=attention_error,
                                     target=int(logits.argmax()),reference_logits=json.dumps(hf.logits.tolist()),
                                     explicit_logits=json.dumps(logits.tolist())))
            del hf,tape
        print('FORWARD_DONE',DS,'42 inputs',flush=True)
        for row in load_texts(DS).head(5).itertuples():
            sid,text=row.sentence_id,row.text
            inputs=tokenizer(text,return_tensors='pt')
            result=explainer.explain(inputs)
            repeated=explainer.explain(inputs)
            for method,score in result['scores'].items():
                equal=torch.equal(score,repeated['scores'][method])
                assert equal,(DS,sid,method)
                determinism_rows.append(dict(model=DS,sentence_id=sid,method=method,bit_identical=equal))
            for start in ('target','others'):
                for audit in result['audits'][start]:
                    assert audit['finite'],(DS,sid,audit)
                    mass=audit['normalized_mass']
                    if audit['raw_mass']==0:
                        assert mass==0
                    else:
                        assert abs(mass-1)<=1e-6,(DS,sid,audit)
                    audit_rows.append(dict(model=DS,sentence_id=sid,start=start,**audit))
            t=model.bert.embeddings.word_embeddings(inputs['input_ids']).detach().requires_grad_(True)
            hf_inputs={k:v for k,v in inputs.items() if k!='input_ids'}
            out=model(inputs_embeds=t,**hf_inputs)
            reference=(t*torch.autograd.grad(out.logits[0,result['target']],t)[0]).detach().sum(-1)[0]
            error=float((reference-result['scores']['grad_x_input']).abs().max())
            assert error<=1e-6,(DS,sid,error)
            gradient_rows.append(dict(model=DS,sentence_id=sid,max_abs_error=error))
            assert result['relevance']['contrast']['hidden'].shape[:2]==(13,1)
            assert result['attentions'].shape[:3]==(12,1,12)
            for kind in result['relevance']:
                assert all(torch.isfinite(r).all() for r in result['relevance'][kind].values())
            print('EXPLANATION_CHECKED',DS,sid,'gxi_error',error,flush=True)
        assert all(p._version==model_before[n] for n,p in model.named_parameters()),'Model weights mutated'
        assert hook_snapshot()==native_hooks,'Explainer changed native model hooks'
        del model,explainer,ns,result,repeated,out,t
    for name,rows in [('forward_parity',forward_rows),('gradient_x_input',gradient_rows),('determinism',determinism_rows),('normalization_audit',audit_rows)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    saved=pd.read_csv(OUT/'forward_parity.csv')
    assert len(saved)==84 and saved.logits_error.max()<=1e-5
    status.update(state='complete',complete=True,unit_tests=units,forward_cases=len(saved),
                  forward_max_abs_error=float(saved.logits_error.max()),
                  gradient_cases=len(gradient_rows),gradient_max_abs_error=max(r['max_abs_error'] for r in gradient_rows),
                  deterministic_method_cases=len(determinism_rows),normalization_checks=len(audit_rows),
                  normalization_max_error=max(abs(r['normalized_mass']-1) for r in audit_rows if r['raw_mass']!=0),
                  zero_relevance_cases=sum(r['raw_mass']==0 for r in audit_rows),
                  source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),EXP/'code/bert_abslrp.py',EXP/'code/primitive_rules.py',EXP/'code/abslrp_setup.py']})
except Exception as exc:
    status.update(state='failed',complete=False,error=repr(exc))
    raise
finally:
    status['finished_utc']=datetime.now(timezone.utc).isoformat()
    save_json('STATUS.json',status)
print(json.dumps(status,indent=2),flush=True)
