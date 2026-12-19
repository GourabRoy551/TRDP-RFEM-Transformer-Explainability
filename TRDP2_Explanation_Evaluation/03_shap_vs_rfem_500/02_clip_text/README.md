# CLIP text RFEM

The readout uses the end-of-text token. Tokens are mapped to the same words as in Partition SHAP, with the same zero-shot prompt ensemble. See the [experiment configuration](config/experiment_config.json) for the frozen inputs and numerical settings.

In the [prepared workspace](../../../docs/reproducibility.md), open `rfem_500_experiments/clip_text_rfem_500/`. Start with `python src/generate.py --help` and the smoke selection. The full evaluation also needs the earlier SHAP outputs.

[Browse the plots, tables and full downloads](results/)
