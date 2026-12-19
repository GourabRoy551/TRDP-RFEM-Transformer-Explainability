# Comparing Partition SHAP with RFEM

We kept the examples and the evaluation code fixed so each comparison could be paired by sentence or image. The original implementation uses slightly different filters for the three encoders. The [baseline specification](SPEC_LOCK.md) records those differences. The [BERT sensitivity test](SPEC_AMENDMENT_01.md) is a separate analysis.

| Implementation | Readout |
|---|---|
| [BERT](01_bert/) | CLS, with the original binary filter |
| [CLIP text](02_clip_text/) | End-of-text token with causal attention |
| [CLIP vision](03_clip_vision/) | CLS attention to 49 patches |

All three use K = 0, 0.3, 0.5 and 1.0. The [paired comparison](04_comparison/) includes the saved per-sample values and the [shared tests](shared/tests/) check intermediate tensors against eight frozen fixtures.

In the [prepared workspace](../../docs/reproducibility.md), open `rfem_500_experiments/`. See the [reproduction guide](../../docs/reproducibility.md) before running the full evaluations.

[Browse results by study](../../docs/results.md)
