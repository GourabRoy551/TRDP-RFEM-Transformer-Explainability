"""CPU construction from frozen source texts and their saved solo predictions."""
from experiment_common import *
ENV=gpu_guard.assert_rfem_env(require_cuda=False)
OUT=EXP/'outputs/mosaics';OUT.mkdir(parents=True,exist_ok=True)
summary={}
for ds in ['sst2','agnews']:
    namespace=dict(globals());exec_shared(ds,namespace)
    cfg=DATASETS[ds]
    tokenizer=BertTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True)
    texts=load_texts(ds).set_index('sentence_id')
    raw=read_chunks(SAVED_RUNS[ds]['ours'],'metrics_all_orders')
    raw=raw[(raw.method=='raw_attention')&(raw.order_id=='position_ties')].set_index('sentence_id')
    assert raw.index.is_unique and set(raw.index)==set(texts.index)
    # Conservative length interpretation: <=60 INCLUDING the two special tokens.
    eligible=texts.join(raw[['target_class','p_original_cpu','n_tokens']])
    eligible['eligible']=(eligible.target_class==eligible.label)&(eligible.p_original_cpu>=.9)&(eligible.n_tokens<=60)
    eligible.reset_index().to_csv(OUT/f'eligibility_{ds}.csv',index=False)
    pools={label:eligible[(eligible.label==label)&eligible.eligible] for label in range(2 if ds=='sst2' else 4)}
    assert all(len(p)>0 for p in pools.values()),'No eligible source in a class; do not change filters silently'
    rng=np.random.default_rng(42);rows=[];seen=set()
    for mosaic in range(250):
        while True:
            selected=[p.iloc[int(rng.integers(len(p)))].name for p in pools.values()]
            if tuple(selected) not in seen: seen.add(tuple(selected));break
        order=rng.permutation(len(selected)).tolist()
        orders=[order,order[::-1]] if ds=='sst2' else [order]
        target=mosaic%len(pools)
        for version,arrangement in enumerate(orders):
            ids=[selected[i] for i in arrangement]
            strings=[texts.loc[sid,'text'] for sid in ids]
            text=' '.join(strings)
            bodies=[tokenizer(s,add_special_tokens=False)['input_ids'] for s in strings]
            encoded=tokenizer(text)['input_ids']
            assert encoded==[tokenizer.cls_token_id]+[x for body in bodies for x in body]+[tokenizer.sep_token_id]
            assert len(encoded)<=512
            tokens=tokenizer.convert_ids_to_tokens(encoded);groups=namespace['word_groups'](tokens)
            parts=[];position=1;char=0;word_parts=[]
            for part,(sid,part_text,body) in enumerate(zip(ids,strings,bodies)):
                label=int(texts.loc[sid,'label'])
                parts.append(dict(part=part,source_id=sid,label=label,token_start=position,token_end=position+len(body),
                                  char_start=char,char_end=char+len(part_text),source_probability=float(eligible.loc[sid,'p_original_cpu'])))
                position+=len(body);char+=len(part_text)+1
            for group in groups:
                membership=[p['part'] for p in parts if all(p['token_start']<=j<p['token_end'] for j in group['positions'])]
                assert len(membership)==1
                word_parts.append(membership[0])
            target_part=next(p['part'] for p in parts if p['label']==target)
            chance=sum(i==target_part for i in word_parts)/len(word_parts)
            rows.append(dict(mosaic_id=f'{ds}_mosaic_{mosaic:03d}_{version}',pair_id=mosaic,order_version=version,
                             text=text,target=target,target_part=target_part,n_tokens=len(encoded),n_words=len(groups),
                             chance=chance,source_ids=json.dumps(ids),parts=json.dumps(parts),word_parts=json.dumps(word_parts),
                             words=json.dumps([g['word'] for g in groups])))
    frame=pd.DataFrame(rows)
    assert len(frame)==(500 if ds=='sst2' else 250) and frame.mosaic_id.is_unique
    frame.to_csv(OUT/f'mosaics_{ds}.csv',index=False)
    summary[ds]=dict(n_inputs=len(frame),n_unique_source_combinations=250,eligible_per_class={int(k):len(v) for k,v in pools.items()},
                     targets=frame.target.value_counts().sort_index().to_dict(),max_tokens=int(frame.n_tokens.max()),
                     source_reuse='Allowed across mosaics; each class sampled independently with replacement; duplicate source combinations rejected',
                     length_filter='<=60 tokens per solo input including CLS/SEP',seed=42,
                     saved_solo_prediction_source=str(SAVED_RUNS[ds]['ours']),
                     csv_sha256=hashlib.sha256((OUT/f'mosaics_{ds}.csv').read_bytes()).hexdigest())
    print(ds,summary[ds],flush=True)
write_json(OUT/'construction.json',summary)
