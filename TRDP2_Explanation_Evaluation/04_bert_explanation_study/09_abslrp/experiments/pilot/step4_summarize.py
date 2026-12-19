"""CPU-only summary of saved pilot metrics, correctness and runtime estimates."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'abslrp_bert'
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['MPLCONFIGDIR']=str(EXP/'tmp/matplotlib')
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
exec(compile(DATASETS['sst2']['shared'].read_text(encoding='utf-8'),'shared','exec'),globals())
OUT=EXP/'outputs/pilot'
gate=json.loads((OUT/'precision/STATUS.json').read_text());assert gate['gate_passed']
precision=pd.read_csv(OUT/'precision/precision.csv')
assert len(precision)==120 and (precision.spearman>=.999).all() and precision.same_top.all()
main_rows=[];runtime_rows=[];checks={};sample_rows=[]
for ds in ['sst2','agnews']:
    folder=OUT/ds
    state=json.loads((folder/'STATUS.json').read_text());assert state['complete'] and state['completed']==51
    per=pd.read_csv(folder/'per_sentence.csv');timing=pd.read_csv(folder/'pilot_timing.csv')
    assert timing.sentence_id.nunique()==51 and per.sentence_id.nunique()==51
    text=pd.read_csv(folder/'pilot_texts.csv')
    for method in ['abslrp','abslrp_target','grad_x_input','random_control']:
        subset=per[per.method==method];assert len(subset)==51
        valid=subset[subset.evaluable.astype(str).str.lower().eq('true')]
        row=dict(dataset=ds,method=method,n_texts=51,evaluable=len(valid),excluded=51-len(valid))
        for off,metric in enumerate(METRICS):
            lo,hi=bootstrap_ci_batched(valid[metric].to_numpy(),seed_offset=off)
            row.update({metric:float(valid[metric].mean()),metric+'_ci_low':float(lo),metric+'_ci_high':float(hi)})
        main_rows.append(row)
    first50=set(load_texts(ds).head(50).sentence_id)
    runtime=timing[timing.sentence_id.isin(first50)]
    assert len(runtime)==50
    for method in ['abslrp','abslrp_target','grad_x_input']:
        runtime_rows.append(dict(dataset=ds,kind='method_gpu_forward_plus_explanation',method=method,
                                 n=50,median_s=float(runtime[method].median()),mean_s=float(runtime[method].mean())))
    per_text=runtime.wall_s.to_numpy()
    lo,hi=bootstrap_ci_batched(per_text,seed_offset=100)
    n_full=DATASETS[ds]['n_texts']
    runtime_rows.append(dict(dataset=ds,kind='all_three_methods_plus_unchanged_evaluation',method='joint_run',n=50,
                             median_s=float(np.median(per_text)),mean_s=float(per_text.mean()),mean_ci_low_s=float(lo),mean_ci_high_s=float(hi),
                             n_full=n_full,projected_full_minutes=float(per_text.mean()*n_full*1.1/60),
                             projected_upper95_minutes=float(hi*n_full*1.1/60)))
    assert timing.lerf_iauc_max_error.max()<=1e-12 and timing.delta_identity_max_error.max()<=1e-12
    assert timing.reverse_curve_max_error.max()<=1e-12 and timing.cpu_scorer_max_gap.max()<1e-4
    checks[ds]=dict(lerf_iauc_max_error=float(timing.lerf_iauc_max_error.max()),
                    delta_identity_max_error=float(timing.delta_identity_max_error.max()),
                    reverse_curve_max_error=float(timing.reverse_curve_max_error.max()),
                    cpu_scorer_max_gap=float(timing.cpu_scorer_max_gap.max()),
                    peak_temperatures_c=state['peak_temperatures_c'],thermal_reason=state['thermal_reason'],
                    observed_wall_s=state['wall_s_this_session'])
    for label,count in text.label.value_counts().items(): sample_rows.append(dict(dataset=ds,label=int(label),n=int(count)))
pd.DataFrame(main_rows).to_csv(OUT/'PILOT_main_table.csv',index=False)
pd.DataFrame(runtime_rows).to_csv(OUT/'PILOT_runtime.csv',index=False)
pd.DataFrame(sample_rows).to_csv(OUT/'PILOT_label_counts.csv',index=False)
(OUT/'PILOT_checks.json').write_text(json.dumps(dict(precision=gate,evaluation=checks),indent=2),encoding='utf-8')
saved=pd.read_csv(OUT/'PILOT_main_table.csv');assert len(saved)==8
numbers=json.loads((EXP/'abslrp_numbers.json').read_text(encoding='utf-8-sig'))
for row in saved.to_dict('records'):
    numbers[f"STEP4_{row['dataset']}_{row['method']}"]=row
for row in pd.read_csv(OUT/'PILOT_runtime.csv').to_dict('records'):
    numbers[f"STEP4_{row['dataset']}_{row['method']}_runtime"]={k:(None if isinstance(v,float) and np.isnan(v) else v) for k,v in row.items()}
numbers['STEP4_precision_min_spearman']=float(precision.spearman.min())
numbers['STEP4_precision_comparisons']=len(precision)
for ds,data in checks.items(): numbers[f'STEP4_{ds}_checks']=data
(EXP/'abslrp_numbers.json').write_text(json.dumps(numbers,indent=2),encoding='utf-8')
print(saved[['dataset','method','evaluable','dauc','iauc','delta_af','delta_af_ci_low','delta_af_ci_high']].to_string(index=False))
print(pd.DataFrame(runtime_rows).to_string(index=False))
print(json.dumps(checks,indent=2))
def md_table(frame,columns):
    lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for _,row in frame.iterrows():
        cells=[]
        for col in columns:
            value=row[col]
            cells.append(f'{value:.4f}' if isinstance(value,(float,np.floating)) else str(value))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)
runtime_table=pd.read_csv(OUT/'PILOT_runtime.csv')
joint=runtime_table[runtime_table.method=='joint_run']
total_point=float(joint.projected_full_minutes.sum())
total_upper=float(joint.projected_upper95_minutes.sum())
lines=[
    '# Step 4: precision gate and GPU evaluation pilot',
    '', 'Completed on 2026-11-22. Step 5 has NOT started. Explicit user approval is required before full runs.',
    '', '## Correctness', '',
    f"First 20 frozen texts per dataset, all three methods: {len(precision)} CPU-float64/GPU-float32 word-ranking comparisons.",
    f"All pass Spearman >= 0.999; minimum {precision.spearman.min():.12f}. All top words match.",
    '',md_table(pd.read_csv(OUT/'precision/summary.csv'),['dataset','method','n','min_spearman','same_top_share']),
    '', 'The unchanged evaluate_sentence and collapse_metrics ran on the first 50 frozen texts plus S9/D1 (51 per dataset).',
    'LeRF deletion equals reversed MoRF insertion for every text, method and order, including the controls.',
    'Saved raw metrics assert lerf_auc == iauc and delta_af == iauc - dauc to 1e-12. LeRF is not a separate metric here.',
    'CPU/GPU predicted-class probabilities satisfy the unchanged 1e-4 tolerance. See PILOT_checks.json for measured maxima.',
    '', '## Pilot results (not full-dataset results)', '',
    md_table(saved,['dataset','method','evaluable','dauc','iauc','delta_af','delta_af_ci_low','delta_af_ci_high']),
    '', 'Intervals use the unchanged 2,000-draw bootstrap; evaluable counts exclude empty/constant or single-word maps.',
    'The samples are the required first frozen texts, not a representative random pilot. In particular, all 50 AG News texts',
    'and D1 are World examples. These pilot scores cannot establish performance on Sports, Business or Sci/Tech.',
    'Do not compare these pilot means directly with the seven full-dataset baseline means to declare a winner.',
    '', '## Runtime and thermal record', '',
    md_table(runtime_table[runtime_table.method!='joint_run'],['dataset','method','n','median_s','mean_s']),
    '', 'Method times are synchronized GPU forward + explanation after five warmup texts. Target-only reuses the measured',
    'positive traversal time; contrast includes positive and negative traversals. Gradient x Input includes its own forward.',
    'These are measured costs of the current implementation, including per-operation audit collection and synchronization,',
    'not a claim that the algorithm has an optimized lower-bound cost. No performance rules were changed during timing.',
    '',md_table(joint,['dataset','n_full','median_s','mean_s','projected_full_minutes','projected_upper95_minutes']),
    '',f'Combined projected full runtime: {total_point:.2f} minutes; sum of per-dataset upper-95%-mean projections: {total_upper:.2f} minutes.',
    'Projection uses first 50 texts only, excludes the demonstration, and includes all three methods plus unchanged evaluation.',
    'Both projections include 10% overhead. The upper projection is a planning estimate, not a guaranteed finish time or a joint 95% interval.',
    'Text length, non-World topics, additional intermediate-aggregate storage and laptop thermal behavior can change full-run time.',
    '', 'Peak observed readings and actual session wall times:', '', '```json',json.dumps(checks,indent=2),'```',
    '', 'The precision stage peaks are in precision/STATUS.json. No stage reported a thermal stop.',
    'CPU temperature sensor was unavailable; GPU and ACPI were readable. Peaks are maxima of sampled readings.',
    'All GPU stages used unchanged abslrp_guard, the active outer watchdog and unchanged shared SensorLimitWatchdog limits.',
    'Stop checks ran between texts, relevance layers and scorer batches. No flag or lock was manually removed.',
    '', '## Checkpointing, storage and scope', '',
    'Each completed pilot text has its own DONE.json written only after metrics, curves, perturbations, diagnostics and token scores.',
    'This is more frequent than the 100-text checkpoint interval, appropriate for a 51-text pilot. Re-running skips completed texts.',
    'Precision comparisons and score arrays are saved after every text, including any failures. Both precision and pilot scripts refuse',
    'to proceed without their required gates. There were zero failed precision comparisons.',
    'No existing method was rerun on the main datasets. No package or model was downloaded in this step.',
    'The cuBLAS first-backward context warning was retained in stderr; all numerical checks completed.',
    'Protected-file and watchdog-tool verification: preservation/STEP4_VERIFICATION.txt.',
    '', '## Rerun commands', '', 'From the project root, with the absLRP outer watchdog running:', '', '```powershell',
    "& '__RFEM_PYTHON__' -B abslrp_bert/code/step4_precision.py",
    "& '__RFEM_PYTHON__' -B abslrp_bert/code/step4_pilot.py sst2",
    "& '__RFEM_PYTHON__' -B abslrp_bert/code/step4_pilot.py agnews",
    "& '__RFEM_PYTHON__' -B abslrp_bert/code/step4_summarize.py", '```',
    '', '## Approval boundary', '',
    'The proposed next action is Step 5: run the three new methods on all 872 SST-2 texts and the frozen 1,000 AG News texts,',
    'using the same protocol and guards, checkpoint every 100 texts, with resume and saved per-text layer/head/branch aggregates.',
    'Start long runs in a separate terminal and keep all logs, flags, locks and outputs inside abslrp_bert.',
    'Do not start this action until the user explicitly approves Step 5.'
]
(EXP/'STEP4_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(OUT/'STEP4_STATUS.json').write_text(json.dumps(dict(step=4,state='complete',complete=True,precision_passed=True,
    evaluation_identity_passed=True,pilot_texts_per_dataset=51,projected_full_minutes=total_point,
    projected_upper95_minutes=total_upper,full_runs_started=False,next_step=5,awaiting='explicit approval',env=ENV),indent=2),encoding='utf-8')
