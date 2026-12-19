# TRDP I | RFEM foundations

We began by looking at individual sentences and images. For each one, we could follow a score from the first attention matrix through the layers to the final explanation. The first thing we wanted to understand was why a few special tokens could dominate the result.

[Project home](../) · [TRDP II](../TRDP2_Explanation_Evaluation/) · [Reproduction guide](../docs/reproducibility.md#trdp-i) · [Full downloads](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/tag/trdp1-results-v1)

## Experiments

| Study | Question | Saved results |
|---|---|---|
| [1. Original RFEM](01_original_rfem/) | How does the same procedure behave across encoders? | [BERT](01_original_rfem/results/bert/) · [CLIP text](01_original_rfem/results/clip_text/) · [CLIP vision](01_original_rfem/results/clip_vision/) |
| [2. Sink-aware RFEM](02_sink_aware_rfem/) | What changes when special tokens are left out of the threshold estimate? | [BERT](02_sink_aware_rfem/results/bert/) · [CLIP text](02_sink_aware_rfem/results/clip_text/) · [CLIP vision](02_sink_aware_rfem/results/clip_vision/) |
| [3. Gradient-weighted RFEM](03_gradient_weighted_rfem/) | What happens when class gradients determine the head weights? | [Ten reviews](03_gradient_weighted_rfem/results/bert/) |
| [4. SST-2 sink analysis](04_sst2_sink_analysis_10k/) | Does the pattern persist across 10,000 training rows? | [Summary and 12 worked examples](04_sst2_sink_analysis_10k/results/) |
| [5. BERT variants](05_bert_variants_faithfulness_10k/) | How do masking and restoration affect the prediction? | [AOPC and AUC measurements](05_bert_variants_faithfulness_10k/results/) |

## The sentence that carried over to TRDP II

Here is the original BERT threshold sweep for review S3. At K = 0 the filter kept four displayed positions. At K = 1 it kept none.

![S3, original RFEM at four thresholds](01_original_rfem/results/bert/plots/S3_k_sweep.png)

Compare the [sink-aware sweep](02_sink_aware_rfem/results/bert/plots/S3_k_sweep.png), the [gradient-weighted sweep](03_gradient_weighted_rfem/results/bert/plots/S3_k_sweep.png) and the [later SHAP explanation](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/results/plots/S3/S3_SHAP_word_bar.png).

The [five-example notebook](notebooks/bert_unweighted_rfem_examples.ipynb) averages the filtered heads equally. We kept it separate from the weighted scripts and cleared the embedded outputs for a smaller, readable notebook. The [implementation guide](../docs/implementation_variants.md) records the differences.

Each [plot entry](plot_sources.csv) identifies the original PDF inside its ZIP. Earlier exports and selected figures from the presentation are in the [historical figure archive](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/historical-figures.zip). These include repeated views of the same experiment.
