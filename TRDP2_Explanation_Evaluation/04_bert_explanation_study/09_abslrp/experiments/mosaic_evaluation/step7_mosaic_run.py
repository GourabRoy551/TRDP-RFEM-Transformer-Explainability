"""All ten methods on frozen mosaics: first 20 pilot, then remainder, resumable."""
from experiment_common import *
from bert_abslrp import BertAbsLRP
sys.path.insert(0,str(AGN/'04_kernel_shap'))
import kshap_core
ENV=gpu_guard.assert_rfem_env()
DS=sys.argv[1];assert DS in ['sst2','agnews']
exec(compile((EXP/'code/abslrp_setup.py').read_text(encoding='utf-8'),'abslrp_setup.py','exec'),globals())
def json_save(path,obj): return write_json(path,obj)
OUT=EXP/'outputs/mosaics'/DS;OUT.mkdir(parents=True,exist_ok=True)
texts=pd.read_csv(EXP/'outputs/mosaics'/f'mosaics_{DS}.csv')
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
SCORE_DEVICE=torch.device('cuda')
# Original methods: definitions extracted unchanged; no module-level writers run.
load_functions(CFG['source'],['attention_rollout','rfem_per_head_rollout','rfem_k_sigma_filter','rfem_aggregate_heads_weighted'],globals())
load_functions(AGN/'03_bert_embedding/expD_eval.py',['norm_weighted_cls'],globals())
LAST=model.bert.encoder.layer[-1];H=model.config.num_attention_heads;DH=model.config.hidden_size//H
src=ROOT/'src/run_simple_comparison.py'
MEGHNA_SOURCE=ROOT/'references/meghna/rfem_bert_functions.py'
assert sha256_file(MEGHNA_SOURCE)=='cd134edb1cdbff8894be4e992f4fbdb1368a5c223e6c368af09aaaba5efbe358'
load_functions(src,['load_meghna_class'],globals())
MeghnaRFEM=load_meghna_class()
notebook=AGN/'02_meghna_rfem/02_meghna_rfem_agnews.ipynb'
cells=json.loads(notebook.read_text(encoding='utf-8'))['cells']
adapter=next(''.join(c['source']) for c in cells if c['cell_type']=='code' and 'def install_get_attn' in ''.join(c['source']))
tree=ast.parse(adapter)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install_get_attn'],type_ignores=[]),str(notebook),'exec'),globals())

class GuardedWatchdog(SensorLimitWatchdog):
    def tripped(self):
        if abslrp_guard.thermal_stop_requested() and not self.stop_event.is_set():
            self.reason='outer THERMAL_STOP.flag';self.stop_event.set()
        return super().tripped()
def check_stop():
    if abslrp_guard.thermal_stop_requested() or watchdog.tripped(): raise ThermalStop(watchdog.reason or 'thermal stop')
class GuardedScorer:
    def __init__(self,net): self.net=net
    def __call__(self,**kwargs): check_stop();return self.net(**kwargs)

def focus(score,word_parts,target_part):
    positive=np.maximum(np.asarray(score,float),0)
    total=float(positive.sum())
    return float(positive[np.asarray(word_parts)==target_part].sum()/total) if total>0 else None

status=dict(step=7,dataset=DS,state='running',complete=False,n_inputs=len(texts),env=ENV)
abslrp_guard.require_outer_watchdog()
with abslrp_guard.GpuJob('abslrp Step 7 mosaics '+DS):
    watchdog=GuardedWatchdog(TEMP_LIMITS_C,TEMP_POLL_SECONDS,TEMP_TRIP_CONSECUTIVE,SENSOR_FAILURE_LIMIT,OUT/'temperature_log.csv');watchdog.start()
    try:
        first=watchdog.read()
        if not any(first.get(k) is not None for k in TEMP_LIMITS_C): raise ThermalStop('no readable sensor')
        gpu_model=copy.deepcopy(model).cuda().eval();scorer=GuardedScorer(gpu_model)
        meghna_model=copy.deepcopy(model).cuda().eval();install_get_attn(meghna_model)
        meghna=MeghnaRFEM();meghna.model=meghna_model
        explainer=BertAbsLRP(gpu_model)
        for i,row in enumerate(texts.itertuples()):
            folder=OUT/row.mosaic_id
            if (folder/'DONE.json').exists(): continue
            check_stop();started=time.perf_counter();folder.mkdir(exist_ok=True)
            inputs=tokenizer(row.text,return_tensors='pt');gpu_inputs={k:v.cuda() for k,v in inputs.items()}
            tokens=tokenizer.convert_ids_to_tokens(inputs['input_ids'][0]);groups=word_groups(tokens)
            words=[g['word'] for g in groups];assert words==json.loads(row.words)
            with torch.no_grad():
                out=model(**inputs,output_hidden_states=True)
                raw=out.attentions[-1][0].mean(0)[0].detach()
                with contextlib.redirect_stdout(io.StringIO()):
                    rollout,_=attention_rollout(out.attentions)
                    rolled,_=rfem_per_head_rollout(out.attentions)
                    masks,*_=rfem_k_sigma_filter(rolled,k=0.)
                    ours,_=rfem_aggregate_heads_weighted(masks,rolled)
                nw=norm_weighted_cls(out)
                meg=meghna.generate_rfem(gpu_inputs['input_ids'],gpu_inputs['attention_mask'])[0].detach().cpu()
            assert torch.isfinite(meg).all(),'Meghna method cannot produce a finite mosaic map; stop'
            abs_result=explainer.explain(gpu_inputs,target=int(row.target),check_stop=check_stop)
            maps={m:group_scores(v.cpu(),groups) for m,v in abs_result['scores'].items()}
            maps.update({'raw_attention':group_scores(raw,groups),'attention_rollout':group_scores(rollout[0],groups),
                        'rfem_K0.0':group_scores(ours[0],groups),'norm_weighted':group_scores(nw,groups),'meghna_rfem':group_scores(meg,groups)})
            ids=inputs['input_ids'][0];M=len(groups);target=int(row.target)
            SCORE_BATCH_SIZE=128 if len(tokens)<=100 else 64
            def value_fn(Z):
                check_stop()
                id_list=[masked_input_ids(ids,groups,frozenset(np.flatnonzero(z==0).tolist())) for z in Z]
                return score_inputs(id_list)[:,target]
            ks=kshap_core.kernel_shap(M,value_fn,kshap_core.default_budget(M),
                  np.random.default_rng([SEED,sentence_seed(row.mosaic_id),3,0]),mode='auto')
            assert ks['additivity_error']<1e-5
            maps['kernel_shap']=ks['phi']
            probability=float(out.logits.softmax(-1)[0,target]);assert abs(probability-ks['fx'])<PROB_TOLERANCE
            word_parts=json.loads(row.word_parts);result_rows=[];score_rows=[]
            for method,values in maps.items():
                assert np.isfinite(values).all() and len(values)==M,(method,row.mosaic_id)
                f=focus(values,word_parts,int(row.target_part))
                result_rows.append(dict(mosaic_id=row.mosaic_id,pair_id=row.pair_id,order_version=row.order_version,
                    dataset=DS,method=method,target=target,focus=f,chance=float(row.chance),
                    focus_minus_chance=f-float(row.chance) if f is not None else None,
                    target_probability=probability,n_words=M,defined=f is not None))
                for j,value in enumerate(values): score_rows.append(dict(method=method,word_index=j,word=words[j],part=word_parts[j],score=float(value)))
            # Existing control's five seeded permutations; descending rank weights
            # provide an explicit Focus adaptation where no attribution map exists.
            rng=np.random.default_rng([SEED,sentence_seed(row.mosaic_id),2]);random_focus=[]
            for draw in range(RANDOM_CONTROL_DRAWS):
                order=rng.permutation(M);values=np.empty(M,float);values[order]=np.arange(M,0,-1)
                random_focus.append(focus(values,word_parts,int(row.target_part)))
                for j,value in enumerate(values): score_rows.append(dict(method=f'random_draw_{draw}',word_index=j,word=words[j],part=word_parts[j],score=float(value)))
            f=float(np.mean(random_focus))
            result_rows.append(dict(mosaic_id=row.mosaic_id,pair_id=row.pair_id,order_version=row.order_version,
                dataset=DS,method='random_control',target=target,focus=f,chance=float(row.chance),
                focus_minus_chance=f-float(row.chance),target_probability=probability,n_words=M,defined=True))
            assert len(result_rows)==10
            pd.DataFrame(result_rows).to_csv(folder/'focus.csv',index=False)
            pd.DataFrame(score_rows).to_parquet(folder/'word_scores.parquet',index=False)
            record=dict(mosaic_id=row.mosaic_id,seconds=time.perf_counter()-started,n_methods=10,n_tokens=len(tokens),
                        kshap_budget=ks['budget'],kshap_additivity=ks['additivity_error'],target_probability=probability)
            write_json(folder/'DONE.json',record)
            completed=len(list(OUT.glob('*/DONE.json')))
            if completed==20:
                write_json(OUT/'PILOT_STATUS.json',dict(state='passed',n_inputs=20,n_methods=10,all_maps_computed=True,
                    note='Undefined Focus is counted, not silently excluded. Full run authorized by user.'))
            status.update(completed=completed,peak_temperatures_c=dict(watchdog.peak));json_save(OUT/'STATUS.json',status)
            print(f'{DS} mosaic {completed}/{len(texts)} {row.mosaic_id} {record["seconds"]:.2f}s '+watchdog.status_text(),flush=True)
            del abs_result,out
        assert len(list(OUT.glob('*/DONE.json')))==len(texts)
        status.update(state='complete',complete=True,completed=len(texts))
    except ThermalStop as exc:
        status.update(state='thermal_stop',reason=str(exc));raise
    except Exception as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        paths=sorted(OUT.glob('*/focus.csv'))
        if paths: pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).to_csv(OUT/'focus_all.csv',index=False)
        watchdog.stop()
        if watchdog._thread: watchdog._thread.join(timeout=25)
        status.update(peak_temperatures_c=dict(watchdog.peak),thermal_reason=watchdog.reason,finished_utc=datetime.now(timezone.utc).isoformat())
        json_save(OUT/'STATUS.json',status)
        json_save(OUT/'run_config_mosaics.json',dict(env=ENV,status=status,model=MODEL_NAME,revision=MODEL_REVISION,
            seed=42,shared_sha256=sha256_file(SHARED),meghna_sha256=sha256_file(MEGHNA_SOURCE),
            code_sha256=sha256_file(Path(__file__)),kshap_budget='2M+2048',length_filter='<=60 including special tokens',
            random_control_focus='mean of five seeded descending-rank positive maps',
            source_reuse='Across mosaics allowed; never two parts from same class in one mosaic'))
