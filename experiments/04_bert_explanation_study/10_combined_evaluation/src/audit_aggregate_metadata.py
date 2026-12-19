"""Readback of diagnostic validity and exact R5 title ratio metadata."""
from experiment_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
h=pd.read_parquet(EXP/'tables/ABS_head_shares_per_text.parquet')
b=pd.read_parquet(EXP/'tables/ABS_residual_shares_per_text.parquet')
g=pd.read_csv(EXP/'tables/ABS_group_shares_per_text.csv')
valid=h[h.share.notna()]
sums=valid.groupby(['dataset','sentence_id','layer']).share.sum()
assert np.allclose(sums,1,atol=1e-6,rtol=0)
assert np.allclose(b.attention_branch+b.attention_skip,1,atol=1e-6,rtol=0,equal_nan=False)
assert np.allclose(b.ffn_branch+b.ffn_skip,1,atol=1e-6,rtol=0,equal_nan=False)
defined=g[g.defined.astype(str).str.lower().eq('true')]
assert np.allclose(defined.function+defined.content,1,atol=1e-12,rtol=0)
path=EXP/'figures/R5_cost_faithfulness.csv';r=pd.read_csv(path)
rt=pd.read_csv(EXP/'tables/ABS_runtime.csv');ratios={}
for ds in ['sst2','agnews']:
    t=rt[rt.dataset==ds].set_index('method')
    ratios[ds]=float(t.loc['kernel_shap','median_s_per_text_gpu']/t.loc['abslrp','median_s_per_text_gpu'])
r['kernelshap_abslrp_time_ratio']=r.dataset.map(ratios);r.to_csv(path,index=False)
checked_numbers('FINAL_FIGURE_R5_cost_faithfulness',path)
result=dict(head_rows=len(h),undefined_head_shares=int(h.share.isna().sum()),residual_rows=len(b),
    residual_all_finite=bool(np.isfinite(b.select_dtypes(include='number')).all().all()),
    group_defined_counts=defined.groupby(['dataset','method']).size().reset_index(name='n').to_dict(orient='records'),
    title_runtime_ratios=ratios,env=ENV)
write_json(EXP/'outputs/checks/aggregate_metadata_audit.json',result)
print(result,flush=True)
