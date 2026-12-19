# How we computed RFEM

The first check I use is [sentence S3](../TRDP1_RFEM_Foundations/01_original_rfem/results/bert/). I can follow a single attention head, inspect its histogram, see which entries pass the threshold and then compare the four final word rankings.

## 1. Follow each head through the layers

For each head we start with the identity matrix. At layer $l$ we add the residual connection to attention $A_h^l$, divide each row by its sum and multiply by the accumulated rollout from the earlier layers.

$$R_h^0 = I, \qquad R_h^l = \mathrm{RowNorm}(A_h^l + I)R_h^{l-1}$$

The [standard rollout baseline](../TRDP1_RFEM_Foundations/01_original_rfem/code/rfem_pipeline.py) averages the attention heads before rolling through the layers. RFEM keeps the head index separate until aggregation.

## 2. Apply the per-head threshold

For the selected entries in each final rollout matrix, compute the mean and population standard deviation. An entry passes when it is at least $\mu_h + K\sigma_h$. We swept K over 0, 0.3, 0.5 and 1.0.

The choice of entries matters. Original BERT uses the whole matrix. CLIP text uses the lower triangle, including its diagonal, because a token cannot attend to a later token. The [sink-aware runs](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/) estimate statistics on selected positions of the readout row.

## 3. Combine heads and read out relevance

For the original weighted pipelines the weight is the largest rollout entry in a head before filtering. The combined map sums the filtered matrices multiplied by those weights. The weights are not divided by their sum. The [notebook and gradient variants](implementation_variants.md) use other rules.

BERT reads row zero. CLIP text reads the end-of-text row. CLIP vision reads the CLS scores for 49 patches in a 7 by 7 grid. The original overlays are exploratory visualizations. The later COCO benchmark makes crop geometry explicit.

## 4. Evaluate the ranking

A high relevance value alone cannot tell us whether a word supports or opposes a class. We checked what happened when we perturbed the input and kept the target fixed. The [metrics guide](evaluation_metrics.md) explains how the protocol changed across the studies.

[Original scripts](../TRDP1_RFEM_Foundations/01_original_rfem/code/) · [TRDP II baseline specification](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/SPEC_LOCK.md) · [Study index](experiment_index.md)
