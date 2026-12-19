# Gradient-weighted RFEM on BERT

[Experiment](../../) · [All results](../../../../docs/results.md) · [Download 470 original figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/03-gradient-weighted-bert.zip)

Each panel uses the same sentence and a different threshold. The bars show the surviving token scores after filtering and head aggregation. This pilot conditions the gradient on the supplied sentence label.

![Gradient-weighted RFEM on Sentence S3 at four K values](plots/S3_k_sweep.png)

### Sentence S3 in detail

[First attention head](plots/S3_first_head.png) · [Histogram](plots/S3_histogram.png) · [Filtered head](plots/S3_filtered_head.png) · [Sparsity](plots/S3_sparsity.png) · [Weighted map](plots/S3_weighted_map.png)

The filter diagnostics use K = 0.5. The sweep shows K = 0, 0.3, 0.5 and 1.0.

| K sweep | Original example |
|---|---|
| [S1](plots/S1_k_sweep.png) | The film is a beautiful and moving portrait of human resilience. |
| [S2](plots/S2_k_sweep.png) | This movie is an absolute waste of time and money. |
| [S3](plots/S3_k_sweep.png) | It's a bit slow at times but the performances are outstanding. |
| [S4](plots/S4_k_sweep.png) | A dull, tedious and completely forgettable experience. |
| [S5](plots/S5_k_sweep.png) | The direction is inspired and the acting is nothing short of brilliant. |
| [S6](plots/S6_k_sweep.png) | A masterpiece of storytelling with breathtaking visuals and emotion. |
| [S7](plots/S7_k_sweep.png) | Painfully boring and utterly devoid of any originality or charm. |
| [S8](plots/S8_k_sweep.png) | The screenplay is weak but the lead actor delivers a captivating turn. |
| [S9](plots/S9_k_sweep.png) | A hollow and disappointing sequel that betrays everything the original stood for. |
| [S10](plots/S10_k_sweep.png) | Funny, heartfelt and endlessly entertaining from beginning to end. |
