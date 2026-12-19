"""Focus summary, class-balanced targets, undefined maps and paired-order bootstrap."""
from experiment_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
exec_shared('sst2',globals())
rows=[];sst2_only='--sst2-only' in sys.argv
for ds in (['sst2'] if sst2_only else ['sst2','agnews']):
    root=EXP/'outputs/mosaics'/ds
    status=json.loads((root/'STATUS.json').read_text());assert status['complete']
    frame=pd.read_csv(root/'focus_all.csv')
    assert frame.mosaic_id.nunique()==(500 if ds=='sst2' else 250)
    assert frame.groupby('mosaic_id').size().eq(10).all()
    for i,method in enumerate(METHOD_ORDER):
        t=frame[frame.method==method];defined=t[t.defined.astype(str).str.lower().eq('true')]
        assert defined.focus.between(0,1).all()
        units=defined.groupby('pair_id')[['focus','chance','focus_minus_chance']].mean() if ds=='sst2' else defined
        lo,hi=bootstrap_ci_batched(units.focus.to_numpy(),seed_offset=400+i)
        dlo,dhi=bootstrap_ci_batched(units.focus_minus_chance.to_numpy(),seed_offset=450+i)
        rows.append(dict(dataset=ds,method=method,n_inputs=len(t),n_defined=len(defined),undefined=len(t)-len(defined),
                         bootstrap_units=len(units),focus=float(units.focus.mean()),focus_ci_low=lo,focus_ci_high=hi,
                         chance=float(units.chance.mean()),focus_minus_chance=float(units.focus_minus_chance.mean()),
                         difference_ci_low=dlo,difference_ci_high=dhi))
    print(ds,pd.DataFrame(rows).query('dataset == @ds').to_string(index=False),flush=True)
path=EXP/'tables'/('ABS_focus_sst2_complete.csv' if sst2_only else 'ABS_focus.csv');pd.DataFrame(rows).to_csv(path,index=False);checked_numbers('ABS_focus_sst2_complete' if sst2_only else 'ABS_focus',path)
if sst2_only:sys.exit(0)
write_json(EXP/'outputs/STEP7_STATUS.json',dict(step=7,state='complete',n_inputs={'sst2':500,'agnews':250},n_methods=10,
    pilot_inputs_per_dataset=20,optional_robustness='not yet authorized after Step 7',
    adaptation='Text mosaic Focus; SST2 confidence intervals bootstrap paired-order means; source reuse remains a limitation',env=ENV))
