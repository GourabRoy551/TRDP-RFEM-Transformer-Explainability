"""Step 5 full frozen datasets, checkpointed, with visualization aggregates."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'abslrp_bert'
import os
original_hf=os.environ.get('HF_HOME',str(Path(os.environ.get('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'huggingface'))
os.environ['HF_HUB_CACHE']=os.environ.get('HF_HUB_CACHE',os.environ.get('HUGGINGFACE_HUB_CACHE',str(Path(original_hf)/'hub')))
for key,rel in [('TMP','tmp'),('TEMP','tmp'),('MPLCONFIGDIR','tmp/matplotlib'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','cache/torch')]:
    (EXP/rel).mkdir(parents=True,exist_ok=True);os.environ[key]=str(EXP/rel)
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
from bert_abslrp import BertAbsLRP
from primitive_rules import normalize_sum
sys.path.insert(0,str(EXP/'tools'));import abslrp_guard
ENV=gpu_guard.assert_rfem_env()
DS=sys.argv[1];assert DS in ['sst2','agnews']
gate=json.loads((EXP/'outputs/pilot/precision/STATUS.json').read_text())
assert gate['complete'] and gate['gate_passed'] and gate['comparisons']==120,'Precision gate must pass first'
exec(compile((EXP/'code/abslrp_setup.py').read_text(encoding='utf-8'),'abslrp_setup.py','exec'),globals())
_shared_json_save=json_save
def json_save(path,obj):
    for attempt in range(40):
        try: return _shared_json_save(path,obj)
        except PermissionError:
            if attempt==39: raise
            time.sleep(.05)
OUT=EXP/'outputs'/DS;OUT.mkdir(parents=True,exist_ok=True)
CHUNKS=OUT/'texts';CHUNKS.mkdir(exist_ok=True)
SCORE_DEVICE=torch.device('cuda')
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)

class GuardedWatchdog(SensorLimitWatchdog):
    def tripped(self):
        if abslrp_guard.thermal_stop_requested() and not self.stop_event.is_set():
            self.reason='outer THERMAL_STOP.flag';self.stop_event.set()
        return super().tripped()

def check_stop():
    if abslrp_guard.thermal_stop_requested() or watchdog.tripped():
        raise ThermalStop(watchdog.reason or 'thermal stop')

class GuardedScorer:
    def __init__(self,net): self.net=net
    def __call__(self,**kwargs):
        check_stop()
        return self.net(**kwargs)

def explanation_token_scores(r): return r['scores']
def explanation_runtime(t):
    return dict(abslrp=t['gpu_forward_s']+t['positive_s']+t['negative_s'],
                abslrp_target=t['gpu_forward_s']+t['positive_s'],grad_x_input=t['grad_x_input_s'])

texts=load_texts(DS)
assert len(texts)==DATASETS[DS]['n_texts'] and texts.sentence_id.is_unique
texts.to_csv(OUT/'texts.csv',index=False)
previous_status=json.loads((OUT/'STATUS.json').read_text()) if (OUT/'STATUS.json').exists() else {}
if previous_status:
    history=OUT/'session_history';history.mkdir(exist_ok=True)
    json_save(history/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_prior_status.json'),previous_status)
def all_session_peaks(current):
    prior=previous_status.get('peak_temperatures_c',{})
    return {k:max(v for v in [prior.get(k),current.get(k)] if v is not None) if any(v is not None for v in [prior.get(k),current.get(k)]) else None for k in set(prior)|set(current)}
status=dict(step=5,dataset=DS,state='running',complete=False,n_texts=len(texts),env=ENV,warmup_texts=5)

def aggregate_relevance(pos,neg,tape,tokens,groups):
    """Retain per-token/layer relevance plus raw-mass branch/head summaries."""
    arrays={'attn_cls':torch.stack([c['probabilities'][0,:,0].detach().cpu() for c in tape['layers']]).numpy()}
    for start,data in [('target',pos),('others',neg),('contrast',{k:pos[k]-neg[k] for k in pos})]:
        arrays[start+'__hidden']=data['hidden'][:,0].sum(-1).cpu().numpy()
        for component in ['word','position','segment']:
            arrays[start+'__'+component]=data[component][0].sum(-1).cpu().numpy()
        for kind in ['attention','ffn']:
            mass=data['residual_'+kind+'_raw'][:,0].abs().sum((-1,-2))
            arrays[start+'__'+kind+'_mass']=mass.cpu().numpy()
        for kind in ['q','k','v','probability_raw','value_raw']:
            arrays[start+'__'+kind+'_head_mass']=data[kind][:,0].abs().sum((-1,-2)).cpu().numpy()
    arrays['tokens']=np.asarray(tokens)
    return arrays

def checkpoint_bundle():
    done=sorted(CHUNKS.glob('*/DONE.json'))
    if not done: return
    records=[json.loads(p.read_text()) for p in done]
    pd.DataFrame(records).to_csv(OUT/'timing.csv',index=False)
    pd.concat([pd.read_csv(p.parent/'per_sentence.csv') for p in done],ignore_index=True).to_csv(OUT/'per_sentence.csv',index=False)
    bundle=OUT/'chunks';bundle.mkdir(exist_ok=True)
    for start in range(0,len(done),100):
        block=done[start:start+100]
        for kind in ['per_sentence','token_scores']:
            target=bundle/f'{kind}_{start:05d}.parquet'
            frame=pd.concat([pd.read_csv(p.parent/(kind+'.csv'),keep_default_na=kind!='token_scores') for p in block],ignore_index=True)
            frame.to_parquet(target,index=False)
abslrp_guard.require_outer_watchdog()
started=time.perf_counter()
with abslrp_guard.GpuJob('abslrp Step 5 full '+DS):
    watchdog=GuardedWatchdog(TEMP_LIMITS_C,TEMP_POLL_SECONDS,TEMP_TRIP_CONSECUTIVE,SENSOR_FAILURE_LIMIT,OUT/'temperature_log.csv')
    watchdog.start()
    try:
        first=watchdog.read()
        if not any(first.get(k) is not None for k in TEMP_LIMITS_C): raise ThermalStop('no readable sensor')
        gpu_model=copy.deepcopy(model).cuda().eval()
        explainer=BertAbsLRP(gpu_model);scorer=GuardedScorer(gpu_model)
        for row in texts.head(5).itertuples():
            check_stop()
            inputs={k:v.cuda() for k,v in tokenizer(row.text,return_tensors='pt').items()}
            warm=explainer.explain(inputs,check_stop=check_stop)
            del warm
        for i,row in enumerate(texts.itertuples()):
            folder=CHUNKS/row.sentence_id
            if (folder/'DONE.json').is_file(): continue
            check_stop();wall_start=time.perf_counter()
            folder.mkdir(exist_ok=True)
            inputs=tokenizer(row.text,return_tensors='pt')
            t0=time.perf_counter()
            with torch.no_grad(): cpu_output=model(**inputs)
            cpu_s=time.perf_counter()-t0
            cpu_probs=cpu_output.logits.softmax(-1)[0].detach();target=int(cpu_probs.argmax())
            gpu_inputs={k:v.cuda() for k,v in inputs.items()}
            torch.cuda.synchronize();t0=time.perf_counter()
            with torch.no_grad(): logits,tape=explainer.forward(gpu_inputs)
            torch.cuda.synchronize();forward_s=time.perf_counter()-t0
            assert int(logits.argmax())==target
            seed=F.one_hot(torch.tensor([target],device='cuda'),logits.shape[-1]).to(logits.dtype)
            check_stop();torch.cuda.synchronize();t0=time.perf_counter()
            pos,audit_pos=explainer.explain_seed(tape,normalize_sum(seed),check_stop)
            torch.cuda.synchronize();positive_s=time.perf_counter()-t0
            check_stop();torch.cuda.synchronize();t0=time.perf_counter()
            neg,audit_neg=explainer.explain_seed(tape,normalize_sum(1-seed),check_stop)
            torch.cuda.synchronize();negative_s=time.perf_counter()-t0
            check_stop();torch.cuda.synchronize();t0=time.perf_counter()
            gxi=explainer.gradient_x_input(gpu_inputs,target)
            torch.cuda.synchronize();gxi_s=time.perf_counter()-t0
            scores=dict(abslrp=(pos['word']-neg['word']).sum(-1)[0].cpu(),
                        abslrp_target=pos['word'].sum(-1)[0].cpu(),grad_x_input=gxi.cpu())
            tokens=tokenizer.convert_ids_to_tokens(inputs['input_ids'][0]);groups=word_groups(tokens)
            aggregates=aggregate_relevance(pos,neg,tape,tokens,groups)
            timing=dict(gpu_forward_s=forward_s,positive_s=positive_s,negative_s=negative_s,
                        grad_x_input_s=gxi_s,cpu_forward_s=cpu_s)
            r=dict(sid=row.sentence_id,text=row.text,label=int(row.label),prediction=target,
                   probabilities=cpu_probs,input_ids=inputs['input_ids'][0],tokens=tokens,scores=scores,timing=timing)
            check_stop();t0=time.perf_counter();evaluated=evaluate_sentence(r);eval_s=time.perf_counter()-t0
            metrics=evaluated['metrics']
            identity_error=float(abs(metrics.lerf_auc-metrics.iauc).max())
            delta_error=float(abs(metrics.delta_af-(metrics.iauc-metrics.dauc)).max())
            assert identity_error<=1e-12 and delta_error<=1e-12
            curves=evaluated['curves'];reverse_errors=[]
            for _,cur in curves.groupby(['method','order_id']):
                deletion=cur[cur.direction=='deletion_lerf'].sort_values('m').probability.to_numpy()
                insertion=cur[cur.direction=='insertion_morf'].sort_values('m').probability.to_numpy()[::-1]
                reverse_errors.append(float(abs(deletion-insertion).max()))
            assert max(reverse_errors)<=1e-12
            per=collapse_metrics(metrics)
            for name in ['metrics','curves','perturbations','diagnostics']:
                evaluated[name].to_parquet(folder/(name+'.parquet'),index=False)
            np.savez_compressed(folder/'relevance_aggregates.npz',**aggregates)
            per.to_csv(folder/'per_sentence.csv',index=False)
            pd.DataFrame({'sentence_id':row.sentence_id,'position':range(len(tokens)),'token':tokens,
                          **{k:v.numpy() for k,v in scores.items()}}).to_csv(folder/'token_scores.csv',index=False)
            for start,audits in [('target',audit_pos),('others',audit_neg)]:
                assert all(a['finite'] for a in audits)
            record=dict(sentence_id=row.sentence_id,n_tokens=len(tokens),n_groups=len(groups),
                        predicted_class=target,gold_label=int(row.label),p_original=float(cpu_probs[target]),
                        **timing,**explanation_runtime(timing),eval_s=eval_s,wall_s=time.perf_counter()-wall_start,
                        lerf_iauc_max_error=identity_error,delta_identity_max_error=delta_error,
                        reverse_curve_max_error=max(reverse_errors),cpu_scorer_max_gap=float(metrics.cpu_scorer_gap.max()),
                        unique_inputs=evaluated['timing']['unique_inputs'])
            json_save(folder/'DONE.json',record)
            completed=len(list(CHUNKS.glob('*/DONE.json')))
            if completed%100==0: checkpoint_bundle()
            status.update(completed=completed,peak_temperatures_c=all_session_peaks(watchdog.peak))
            json_save(OUT/'STATUS.json',status)
            print(f'{DS} {completed}/{len(texts)} {row.sentence_id} explanation={record["abslrp"]:.3f}s eval={eval_s:.3f}s '+watchdog.status_text(),flush=True)
            del pos,neg,tape,evaluated,cpu_output
        records=[json.loads(p.read_text()) for p in sorted(CHUNKS.glob('*/DONE.json'))]
        assert len(records)==len(texts)
        checkpoint_bundle()
        status.update(state='complete',complete=True,completed=len(records),all_evaluation_identities_passed=True)
    except ThermalStop as exc:
        status.update(state='thermal_stop',reason=str(exc))
        raise
    except Exception as exc:
        status.update(state='failed',error=repr(exc))
        raise
    finally:
        checkpoint_bundle()
        watchdog.stop()
        if watchdog._thread: watchdog._thread.join(timeout=25)
        status.update(peak_temperatures_c=all_session_peaks(watchdog.peak),thermal_reason=watchdog.reason,
                      wall_s_this_session=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat())
        json_save(OUT/'STATUS.json',status)
        json_save(OUT/'run_config_full.json',dict(env=ENV,status=status,model=MODEL_NAME,revision=MODEL_REVISION,
                  shared_code_sha256=sha256_file(SHARED),seed=SEED,tie_draws=TIE_DRAWS,random_draws=RANDOM_CONTROL_DRAWS,
                  bootstrap_draws=BOOTSTRAP_DRAWS,prob_tolerance=PROB_TOLERANCE,tf32=False,chunk_size=CHUNK_SIZE,
                  code_sha256={p.name:sha256_file(p) for p in [Path(__file__),EXP/'code/bert_abslrp.py',EXP/'code/primitive_rules.py']}))
print(json.dumps(status,indent=2))
