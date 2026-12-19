"""First 50 frozen texts + S9/D1, three new methods, unchanged evaluation.
Requires the saved Step 4 precision gate to pass. One GPU job at a time.
"""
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
OUT=EXP/'outputs/pilot'/DS;OUT.mkdir(parents=True,exist_ok=True)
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

texts=load_texts(DS).head(50)
if DS=='sst2':
    demo=pd.DataFrame([dict(sentence_id='S9',text=next(t for sid,t,_ in source_assignment('sentences') if sid=='S9'),label=0)])
else:
    demo=load_demos('agnews').query("demo_id == 'D1'")[['sentence_id','text','label']]
texts=pd.concat([texts,demo],ignore_index=True).drop_duplicates('sentence_id').reset_index(drop=True)
assert len(texts)==51,'Worked example unexpectedly duplicates the pilot sample'
texts.to_csv(OUT/'pilot_texts.csv',index=False)
status=dict(step=4,dataset=DS,state='running',complete=False,n_texts=len(texts),env=ENV,warmup_texts=5)
abslrp_guard.require_outer_watchdog()
started=time.perf_counter()
with abslrp_guard.GpuJob('abslrp Step 4 evaluation pilot '+DS):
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
            per.to_csv(folder/'per_sentence.csv',index=False)
            pd.DataFrame({'position':range(len(tokens)),'token':tokens,**{k:v.numpy() for k,v in scores.items()}}).to_csv(folder/'token_scores.csv',index=False)
            for start,audits in [('target',audit_pos),('others',audit_neg)]:
                assert all(a['finite'] for a in audits)
            record=dict(sentence_id=row.sentence_id,n_tokens=len(tokens),n_groups=len(groups),
                        **timing,**explanation_runtime(timing),eval_s=eval_s,wall_s=time.perf_counter()-wall_start,
                        lerf_iauc_max_error=identity_error,delta_identity_max_error=delta_error,
                        reverse_curve_max_error=max(reverse_errors),cpu_scorer_max_gap=float(metrics.cpu_scorer_gap.max()),
                        unique_inputs=evaluated['timing']['unique_inputs'])
            json_save(folder/'DONE.json',record)
            completed=len(list(CHUNKS.glob('*/DONE.json')))
            status.update(completed=completed,peak_temperatures_c=dict(watchdog.peak))
            json_save(OUT/'STATUS.json',status)
            print(f'{DS} {completed}/{len(texts)} {row.sentence_id} explanation={record["abslrp"]:.3f}s eval={eval_s:.3f}s '+watchdog.status_text(),flush=True)
            del pos,neg,tape,evaluated,cpu_output
        records=[json.loads(p.read_text()) for p in sorted(CHUNKS.glob('*/DONE.json'))]
        assert len(records)==51
        pd.DataFrame(records).to_csv(OUT/'pilot_timing.csv',index=False)
        pd.concat([pd.read_csv(p) for p in sorted(CHUNKS.glob('*/per_sentence.csv'))],ignore_index=True).to_csv(OUT/'per_sentence.csv',index=False)
        status.update(state='complete',complete=True,completed=len(records),all_evaluation_identities_passed=True)
    except ThermalStop as exc:
        status.update(state='thermal_stop',reason=str(exc))
        raise
    except Exception as exc:
        status.update(state='failed',error=repr(exc))
        raise
    finally:
        watchdog.stop()
        if watchdog._thread: watchdog._thread.join(timeout=25)
        status.update(peak_temperatures_c=dict(watchdog.peak),thermal_reason=watchdog.reason,
                      wall_s_this_session=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat())
        json_save(OUT/'STATUS.json',status)
        json_save(OUT/'run_config_pilot.json',dict(env=ENV,status=status,model=MODEL_NAME,revision=MODEL_REVISION,
                  shared_code_sha256=sha256_file(SHARED),seed=SEED,tie_draws=TIE_DRAWS,random_draws=RANDOM_CONTROL_DRAWS,
                  bootstrap_draws=BOOTSTRAP_DRAWS,prob_tolerance=PROB_TOLERANCE,tf32=False,chunk_size=CHUNK_SIZE,
                  code_sha256={p.name:sha256_file(p) for p in [Path(__file__),EXP/'code/bert_abslrp.py',EXP/'code/primitive_rules.py']}))
print(json.dumps(status,indent=2))
