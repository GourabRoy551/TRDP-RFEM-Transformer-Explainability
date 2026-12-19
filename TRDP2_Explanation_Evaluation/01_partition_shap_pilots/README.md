# Partition SHAP pilots

We started with ten sentences so we could read every explanation. The next step was to explain each class separately, then repeat the same comparison with CLIP. The image pilot uses a different target.

| Experiment | What changes |
|---|---|
| [BERT margin](01_bert_margin/) | Explain the positive logit minus the negative logit on S1 to S10. |
| [BERT dual class](02_bert_dual_class/) | Look at the two logits separately and add ten curated SST-2 examples. |
| [CLIP text](03_clip_text_dual_class/) | Replace logits with similarity to two sets of review prompts. |
| [CLIP vision](04_clip_vision/) | Explain image embedding similarity on ten images. |

The first three studies share examples. The images are independent of those sentences.

[Browse results by study](../../docs/results.md)
