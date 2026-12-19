# How much relevance went to special tokens?

At K = 0 the mean share on special tokens was 92.60%. At K = 1 it reached 98.80%. These are averages of per-example shares in the value-preserving 10,000-example run.

[Experiment](../) · [Full archive](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/04-sst2-sink-analysis-10k.zip) · [All results](../../../docs/results.md)

![How much relevance went to special tokens?](plots/rfem_k_value_matrix.png)

## Tables

- [Diagnostic stage summary](tables/diagnostic_stage_summary.csv)
- [Histogram diagnostics summary](tables/histogram_diagnostics_summary.csv)
- [Method summary](tables/method_summary.csv)
- [Method summary by label](tables/method_summary_by_label.csv)
- [Per head summary](tables/per_head_summary.csv)
- [RFEM K summary](tables/rfem_k_summary.csv)
- [Top token categories](tables/top_token_categories.csv)

## Figures

- [Content survival by method](plots/content_survival_by_method.png)
- [Diagnostic histogram threshold summary](plots/diagnostic_histogram_threshold_summary.png)
- [Diagnostic histogram values k0.5](plots/diagnostic_histogram_values_K0.5.png)
- [Diagnostic stage value matrix](plots/diagnostic_stage_value_matrix.png)
- [Entropy by method](plots/entropy_by_method.png)
- [Head sparsity heatmap](plots/head_sparsity_heatmap.png)
- [Method metric value matrix](plots/method_metric_value_matrix.png)
- [RFEM k value matrix](plots/rfem_k_value_matrix.png)
- [RFEM sparsity by k](plots/rfem_sparsity_by_k.png)
- [Sink share by method](plots/sink_share_by_method.png)
- [Top token category by method](plots/top_token_category_by_method.png)
- [Top token category value matrix](plots/top_token_category_value_matrix.png)

## Worked examples

Each row follows one review through the first layer and head, then shows the distribution and the CLS scores. The last two plots use K = 0.5.

| Example | Raw attention | Residual | Normalized | Histogram | CLS scores |
|---|---|---|---|---|---|
| 0 | [A](diagnostic_examples/example_00000/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00000/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00000/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00000/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00000/05_cls_bar_comparison_K0.5.png) |
| 1 | [A](diagnostic_examples/example_00001/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00001/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00001/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00001/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00001/05_cls_bar_comparison_K0.5.png) |
| 2 | [A](diagnostic_examples/example_00002/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00002/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00002/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00002/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00002/05_cls_bar_comparison_K0.5.png) |
| 3 | [A](diagnostic_examples/example_00003/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00003/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00003/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00003/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00003/05_cls_bar_comparison_K0.5.png) |
| 4 | [A](diagnostic_examples/example_00004/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00004/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00004/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00004/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00004/05_cls_bar_comparison_K0.5.png) |
| 5 | [A](diagnostic_examples/example_00005/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00005/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00005/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00005/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00005/05_cls_bar_comparison_K0.5.png) |
| 6 | [A](diagnostic_examples/example_00006/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00006/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00006/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00006/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00006/05_cls_bar_comparison_K0.5.png) |
| 7 | [A](diagnostic_examples/example_00007/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00007/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00007/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00007/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00007/05_cls_bar_comparison_K0.5.png) |
| 8 | [A](diagnostic_examples/example_00008/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00008/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00008/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00008/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00008/05_cls_bar_comparison_K0.5.png) |
| 9 | [A](diagnostic_examples/example_00009/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00009/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00009/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00009/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00009/05_cls_bar_comparison_K0.5.png) |
| 10 | [A](diagnostic_examples/example_00010/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00010/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00010/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00010/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00010/05_cls_bar_comparison_K0.5.png) |
| 11 | [A](diagnostic_examples/example_00011/01_raw_L1H1_matrix.png) | [A + I](diagnostic_examples/example_00011/02_AplusI_L1H1_matrix.png) | [Row norm](diagnostic_examples/example_00011/03_Anorm_L1H1_matrix.png) | [Threshold](diagnostic_examples/example_00011/04_histogram_head1_K0.5.png) | [Comparison](diagnostic_examples/example_00011/05_cls_bar_comparison_K0.5.png) |
