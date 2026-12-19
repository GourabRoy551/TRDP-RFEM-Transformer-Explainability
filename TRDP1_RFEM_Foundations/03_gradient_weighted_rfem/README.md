# Gradient-weighted RFEM

For these ten sentences we used gradients of the supplied class logit to weight the heads. The rollout still uses attention with residual connections. The gradient weights enter when we combine heads after sink-aware filtering.

| Encoder | Implementation | Results | Original PDFs |
|---|---|---|---|
| BERT | [rfem_bert_grad_weighted.py](code/rfem_bert_grad_weighted.py) | [Gallery](results/bert/) | [470 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/03-gradient-weighted-bert.zip) |

The [10,000-example evaluation](../05_bert_variants_faithfulness_10k/) uses the predicted class instead. That distinction matters on misclassified reviews.

[How to run the scripts](../../docs/reproducibility.md#trdp-i) · [Implementation differences](../../docs/implementation_variants.md) · [TRDP I](../)
