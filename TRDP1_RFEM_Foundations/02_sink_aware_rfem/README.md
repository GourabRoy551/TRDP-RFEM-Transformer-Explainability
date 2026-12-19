# Sink-aware RFEM

In the original runs, a large score on a special token could raise the threshold above most word or patch scores. We tried estimating the threshold from the positions we wanted to explain. The readout was the CLS row for BERT and vision, and the end-of-text row for CLIP text.

| Encoder | Implementation | Results | Original PDFs |
|---|---|---|---|
| BERT | [rfem_bert_sink_aware.py](code/rfem_bert_sink_aware.py) | [Gallery](results/bert/) | [460 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-bert.zip) |
| CLIP text | [rfem_clip_text_sink_aware.py](code/rfem_clip_text_sink_aware.py) | [Gallery](results/clip_text/) | [420 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-clip-text.zip) |
| CLIP vision | [rfem_clip_vision_sink_aware.py](code/rfem_clip_vision_sink_aware.py) | [Gallery](results/clip_vision/) | [680 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-clip-vision.zip) |

The BERT variant also preserves the values that pass the filter. Its difference from the original BERT script includes that change as well as the threshold calculation. See the [controlled ablation](../../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/) for a comparison that holds the filter fixed.

[How to run the scripts](../../docs/reproducibility.md#trdp-i) · [Implementation differences](../../docs/implementation_variants.md) · [TRDP I](../)
