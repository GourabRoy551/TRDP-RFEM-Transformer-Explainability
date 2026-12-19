"""Step 4 precision gate on first 20 frozen texts per dataset; guarded GPU.

Save every comparison, including failures, before deciding whether pilot may run.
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
sys.path.insert(0,str(EXP/'tools'))
import abslrp_guard
ENV=gpu_guard.assert_rfem_env()
OUT=EXP/'outputs/pilot/precision';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
shared=DATASETS['sst2']['shared']
exec(compile(shared.read_text(encoding='utf-8'),str(shared),'exec'),globals())

class GuardedWatchdog(SensorLimitWatchdog):
    def tripped(self):
        if abslrp_guard.thermal_stop_requested() and not self.stop_event.is_set():
            self.reason='outer THERMAL_STOP.flag';self.stop_event.set()
        return super().tripped()

def check_stop():
    if abslrp_guard.thermal_stop_requested() or watchdog.tripped():
        raise ThermalStop(watchdog.reason or 'thermal stop')

rows=[]
status=dict(step=4,stage='precision',state='running',complete=False,env=ENV,required_spearman=.999,
            sample='first 20 frozen texts per dataset',gpu_dtype='float32',cpu_dtype='float64')
if (OUT/'precision.csv').is_file(): rows=pd.read_csv(OUT/'precision.csv').to_dict('records')
done={(r['dataset'],r['sentence_id']) for r in rows}
abslrp_guard.require_outer_watchdog()
with abslrp_guard.GpuJob('abslrp Step 4 precision gate'):
    watchdog=GuardedWatchdog(TEMP_LIMITS_C,TEMP_POLL_SECONDS,TEMP_TRIP_CONSECUTIVE,SENSOR_FAILURE_LIMIT,OUT/'temperature_log.csv')
    watchdog.start()
    try:
        first=watchdog.read()
        if not any(first.get(k) is not None for k in TEMP_LIMITS_C): raise ThermalStop('no readable sensor')
        for DS in ['sst2','agnews']:
            check_stop()
            ns=dict(globals());setup=EXP/'code/abslrp_setup.py'
            exec(compile(setup.read_text(encoding='utf-8'),str(setup),'exec'),ns)
            model64=ns['model'].double().eval()
            gpu_model=copy.deepcopy(model64).float().cuda().eval()
            cpu_explainer=BertAbsLRP(model64);gpu_explainer=BertAbsLRP(gpu_model)
            folder=OUT/DS;folder.mkdir(exist_ok=True)
            for i,row in enumerate(load_texts(DS).head(20).itertuples()):
                if (DS,row.sentence_id) in done: continue
                check_stop()
                cpu_inputs=ns['tokenizer'](row.text,return_tensors='pt')
                gpu_inputs={k:v.cuda() for k,v in cpu_inputs.items()}
                cpu=cpu_explainer.explain(cpu_inputs,check_stop=check_stop)
                gpu=gpu_explainer.explain(gpu_inputs,target=cpu['target'],check_stop=check_stop)
                assert int(gpu['logits'].argmax())==cpu['target']
                tokens=ns['tokenizer'].convert_ids_to_tokens(cpu_inputs['input_ids'][0])
                groups=ns['word_groups'](tokens);words=[g['word'] for g in groups]
                arrays={}
                for method in cpu['scores']:
                    a=ns['group_scores'](cpu['scores'][method],groups)
                    b=ns['group_scores'](gpu['scores'][method].cpu(),groups)
                    arrays[method+'__cpu64']=a;arrays[method+'__gpu32']=b
                    rho=float(scipy.stats.spearmanr(a,b).statistic) if len(a)>1 else None
                    same_top=bool(a.argmax()==b.argmax()) if len(a) else None
                    passed=bool(rho is not None and np.isfinite(rho) and rho>=.999)
                    rows.append(dict(dataset=DS,sentence_id=row.sentence_id,method=method,n_words=len(a),
                                     spearman=rho,passes=passed,same_top=same_top,
                                     cpu_top=words[int(a.argmax())],gpu_top=words[int(b.argmax())],
                                     max_abs_difference=float(np.abs(a-b).max()),
                                     max_abs_cpu_score=float(np.abs(a).max()),max_abs_gpu_score=float(np.abs(b).max())))
                np.savez_compressed(folder/(row.sentence_id+'.npz'),**arrays,words=np.asarray(words))
                pd.DataFrame(rows).to_csv(OUT/'precision.csv',index=False)
                status.update(completed_texts=len({(r['dataset'],r['sentence_id']) for r in rows}),
                              peak_temperatures_c=dict(watchdog.peak))
                json_save(OUT/'STATUS.json',status)
                recent=rows[-3:]
                print(DS,i+1,row.sentence_id,[(r['method'],r['spearman'],r['same_top']) for r in recent],flush=True)
                del cpu,gpu
            del cpu_explainer,gpu_explainer,gpu_model,model64,ns
            torch.cuda.empty_cache()
        table=pd.read_csv(OUT/'precision.csv')
        assert len(table)==120 and table.groupby(['dataset','method']).size().eq(20).all()
        failures=table[~table.passes.astype(str).str.lower().eq('true')]
        failures.to_csv(OUT/'failures.csv',index=False)
        summary=table.groupby(['dataset','method']).agg(n=('spearman','size'),min_spearman=('spearman','min'),
                    median_spearman=('spearman','median'),same_top_share=('same_top','mean'),passed=('passes','sum')).reset_index()
        summary.to_csv(OUT/'summary.csv',index=False)
        status.update(state='passed' if failures.empty else 'precision_failed',complete=True,gate_passed=failures.empty,
                      comparisons=len(table),failed_comparisons=len(failures),completed_texts=40,
                      pilot_evaluation_started=False,summary=summary.to_dict('records'))
    except ThermalStop as exc:
        status.update(state='thermal_stop',reason=str(exc))
        raise
    except Exception as exc:
        status.update(state='failed',error=repr(exc))
        raise
    finally:
        pd.DataFrame(rows).to_csv(OUT/'precision.csv',index=False)
        watchdog.stop()
        if watchdog._thread: watchdog._thread.join(timeout=25)
        status.update(peak_temperatures_c=dict(watchdog.peak),thermal_reason=watchdog.reason,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        json_save(OUT/'STATUS.json',status)
        json_save(OUT/'run_config_precision.json',dict(env=ENV,status=status,
                  source_hashes={p.name:sha256_file(p) for p in [Path(__file__),EXP/'code/bert_abslrp.py',EXP/'code/primitive_rules.py']},
                  seed=42,tf32=False,precision='highest',shared_code_sha256=sha256_file(shared)))
print(json.dumps(status,indent=2))
if not status.get('gate_passed'): raise SystemExit('Precision requirement failed; evaluation pilot must not proceed unchanged.')
