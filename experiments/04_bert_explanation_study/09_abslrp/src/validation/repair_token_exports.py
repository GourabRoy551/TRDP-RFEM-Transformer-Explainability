"""Restore literal token 'nan' lost by CSV default NA parsing in chunk export."""
from experiment_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
rows=[]
for ds in ['sst2','agnews']:
    folder=EXP/'outputs'/ds
    assert json.loads((folder/'STATUS.json').read_text())['complete']
    before=hashlib.sha256((folder/'per_sentence.csv').read_bytes()).hexdigest()
    done=sorted((folder/'texts').glob('*/DONE.json'));assert len(done)==DATASETS[ds]['n_texts']
    tokenizer=BertTokenizer.from_pretrained(DATASETS[ds]['model'],revision=DATASETS[ds]['revision'],local_files_only=True)
    texts=load_texts(ds).set_index('sentence_id')
    bad=0;restored=[]
    for start in range(0,len(done),100):
        path=folder/'chunks'/f'token_scores_{start:05d}.parquet'
        old=pd.read_parquet(path);new=[]
        for p in done[start:start+100]:
            t=pd.read_csv(p.parent/'token_scores.csv',keep_default_na=False)
            expected=tokenizer.convert_ids_to_tokens(tokenizer(texts.loc[p.parent.name,'text'])['input_ids'])
            assert t.token.tolist()==expected
            new.append(t)
        new=pd.concat(new,ignore_index=True)
        assert len(old)==len(new)
        for col in old.columns:
            if col=='token':
                missing=old.token.isna();bad+=int(missing.sum())
                assert old.loc[~missing,'token'].tolist()==new.loc[~missing,'token'].tolist()
                restored.extend(new.loc[missing,['sentence_id','position','token']].to_dict(orient='records'))
            elif pd.api.types.is_numeric_dtype(old[col]):assert np.allclose(old[col],new[col],rtol=0,atol=0,equal_nan=True)
            else:assert old[col].tolist()==new[col].tolist()
        if old.token.isna().any():new.to_parquet(path,index=False)
        assert not pd.read_parquet(path).token.isna().any()
    assert hashlib.sha256((folder/'per_sentence.csv').read_bytes()).hexdigest()==before
    rows.append(dict(dataset=ds,texts_checked=len(done),missing_tokens_restored=bad,restored=restored,metrics_sha256_unchanged=before))
write_json(EXP/'outputs/checks/token_export_repair.json',rows)
print(rows,flush=True)
