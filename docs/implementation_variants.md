# Which RFEM implementation produced each result?

Two choices are easy to confuse. One is where we estimate the threshold. The other is what value survives once an entry passes. This table follows the executable functions. Some early script comments describe a different filter.

| Experiment | Statistics | Values that pass | Head aggregation |
|---|---|---|---|
| [Original BERT](../TRDP1_RFEM_Foundations/01_original_rfem/code/rfem_pipeline.py) | Full matrix | One | Weighted sum using the rollout maximum |
| [Original CLIP text](../TRDP1_RFEM_Foundations/01_original_rfem/code/rfem_clip_pipeline.py) | Causal lower triangle | Original score | Weighted sum using the rollout maximum |
| [Original CLIP vision](../TRDP1_RFEM_Foundations/01_original_rfem/code/rfem_clip_vision_pipeline.py) | Full matrix | Original score | Weighted sum using the rollout maximum |
| [BERT notebook](../TRDP1_RFEM_Foundations/notebooks/bert_unweighted_rfem_examples.ipynb) | Full matrix | One | Mean of heads |
| [Sink-aware pilots](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/code/) | Selected CLS or end-of-text row positions | Original score | Weighted sum using the rollout maximum |
| [Gradient-weighted BERT](../TRDP1_RFEM_Foundations/03_gradient_weighted_rfem/code/rfem_bert_grad_weighted.py) | Selected CLS row positions | Original score | Normalized gradient weights, supplied label |
| [SST-2 sink study](../TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/code/quantitative_sink_analysis.py) | Full matrix | Original score | Weighted sum using the rollout maximum |
| [SST-2 variants](../TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/code/bert_variants_analysis.py) | Selected CLS row positions | Original score | Rollout maximum or normalized gradient weights, predicted class |

For gradient weighting we multiply positive class gradients by raw attention, average over the matrix and sum over layers for each head. We normalize the resulting head weights. The rollout itself uses the standard residual attention matrices.

## Connecting the two semesters

We kept the three original scripts byte-for-byte identical to the [frozen copies](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/references/trdp1_snapshot/) checked in the second semester. The [paired BERT benchmark](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/01_bert/) also measures a value-preserving alternative separately.

The TRDP I sink-aware BERT pilot changes both the statistics and the retained values. The [later content-statistics experiment](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/) uses a content-to-content block and holds the filtering rule fixed. The two comparisons answer different questions.

[RFEM steps](rfem_methodology.md) · [Reproduction guide](reproducibility.md)
