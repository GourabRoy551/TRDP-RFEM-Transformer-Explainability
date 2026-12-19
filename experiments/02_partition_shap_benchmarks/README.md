# Partition SHAP benchmarks

The two text experiments share one balanced set of 500 reviews. They answer different questions.

1. [CLIP text design](01_clip_text_improvement/) studies prompts, a linear head, word masking and the SHAP budget.
2. [BERT and CLIP on SST-2](02_bert_vs_clip_text_sst2_500/) compares the fixed zero-shot CLIP model with BERT under a common whole-word protocol.
3. [CLIP on COCO](03_clip_vision_coco_500/) extends the ten-image pilot to 500 images using a fixed image list and target boxes.

See [the input guide](../../docs/datasets.md) for what each stage needs.

[Browse results by study](../../docs/results.md)
