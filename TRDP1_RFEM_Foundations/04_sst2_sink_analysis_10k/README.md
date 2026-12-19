# SST-2 attention sinks on 10,000 training examples

We wanted to know whether the attention sinks visible in the ten reviews persisted on a larger sample. We drew 10,000 training rows with seed 42, preserving the label proportions. Both quantitative studies used the same rows in the same order.

[Results and diagnostics](results/) · [Threshold summary](results/tables/rfem_k_summary.csv) · [Sampling settings](configs/subset_seed42.json) · [Run configuration](configs/sst2_train_10k_sink_validation.json)

The [sampling script](code/make_10k_sst2_subset.py) creates the input to the [analysis](code/quantitative_sink_analysis.py). The analysis retains the rollout values that pass the filter. It compares last-layer attention, rollout and four RFEM thresholds and records 480,000 per-head measurements.

The [separate AOPC configuration](configs/aopc_config_only.json) is the only file saved for that run. I have no completed scores for it. The [variants study](../05_bert_variants_faithfulness_10k/) has the completed perturbation results.

[Run instructions](../../docs/reproducibility.md#trdp-i) · [Windows launchers](scripts/) · [TRDP I](../)
