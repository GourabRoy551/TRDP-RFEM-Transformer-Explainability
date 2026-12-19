# CLIP vision RFEM

The CLS row is reduced to 49 ordered patches. Image preprocessing and the target boxes are shared with the COCO benchmark. See the [experiment configuration](config/experiment_config.json) for the frozen inputs and numerical settings.

In the [prepared workspace](../../../docs/reproducibility.md), open `rfem_500_experiments/clip_vision_rfem_500/`. Start with `python src/generate.py --help` and the smoke selection. The full evaluation also needs the earlier SHAP outputs.

[Browse the plots, tables and full downloads](results/)
