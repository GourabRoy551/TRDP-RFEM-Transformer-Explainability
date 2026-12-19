# Did the highlighted words matter to the classifier?

We masked or kept the highest-ranked content tokens and followed the probability of the original prediction. The four fractions were 10%, 20%, 30% and 50%. The 400,000 AOPC rows cover 10,000 examples, ten method settings and four fractions.

[Experiment](../) · [Full archive](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/05-bert-variants-faithfulness-10k.zip) · [All results](../../../docs/results.md)

![Did the highlighted words matter to the classifier?](plots/iauc_dauc_bar.png)

## Tables

- [AOPC by fraction](aopc/aopc_by_fraction.csv)
- [AOPC summary](aopc/aopc_summary.csv)
- [AUC summary](insertion_deletion/auc_summary.csv)
- [Faithfulness summary](tables/faithfulness_summary.csv)
- [Method summary](tables/method_summary.csv)
- [Per head summary](tables/per_head_summary.csv)
- [RFEM K summary](tables/rfem_k_summary.csv)
- [Top token categories](tables/top_token_categories.csv)

## Figures

- [AOPC comprehensiveness sufficiency boxplot](plots/aopc_comprehensiveness_sufficiency_boxplot.png)
- [Content survival bar](plots/content_survival_bar.png)
- [Entropy boxplot](plots/entropy_boxplot.png)
- [Faithfulness metric matrix](plots/faithfulness_metric_matrix.png)
- [Head sparsity heatmap rfem gw](plots/head_sparsity_heatmap_rfem_gw.png)
- [Head sparsity heatmap rfem sa](plots/head_sparsity_heatmap_rfem_sa.png)
- [Insertion and deletion AUC bar](plots/iauc_dauc_bar.png)
- [Method metric value matrix](plots/method_metric_value_matrix.png)
- [Per variant sparsity by k](plots/per_variant_sparsity_by_k.png)
- [Sink share boxplot](plots/sink_share_boxplot.png)
- [Top token category stacked bar](plots/top_token_category_stacked_bar.png)
