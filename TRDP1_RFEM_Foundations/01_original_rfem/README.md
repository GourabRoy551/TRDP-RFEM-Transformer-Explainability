# Original RFEM

We started with ten short reviews and ten images. For each encoder we followed attention through the layers, kept each head separate and compared the RFEM result with last-layer attention and standard rollout.

| Encoder | Implementation | Results | Original PDFs |
|---|---|---|---|
| BERT | [rfem_pipeline.py](code/rfem_pipeline.py) | [Gallery](results/bert/) | [460 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/01-original-rfem-bert.zip) |
| CLIP text | [rfem_clip_pipeline.py](code/rfem_clip_pipeline.py) | [Gallery](results/clip_text/) | [420 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/01-original-rfem-clip-text.zip) |
| CLIP vision | [rfem_clip_vision_pipeline.py](code/rfem_clip_vision_pipeline.py) | [Gallery](results/clip_vision/) | [680 figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/01-original-rfem-clip-vision.zip) |

[Ten sentences](data/sentences.csv) · [Image identifiers](data/image_manifest.csv) · [Unweighted notebook](../notebooks/bert_unweighted_rfem_examples.ipynb)

The BERT script gives each surviving entry a value of one. Both CLIP scripts keep the original value. We kept all three files unchanged so the second semester’s regression tests can compare them byte for byte.

[How to run the scripts](../../docs/reproducibility.md#trdp-i) · [Implementation differences](../../docs/implementation_variants.md) · [TRDP I](../)
