# BERT RFEM

The primary experiment uses the original binary filter. A secondary run keeps the surviving values to test how much the binarization matters. See the [experiment configuration](config/experiment_config.json) for the frozen inputs and numerical settings.

In the [prepared workspace](../../../docs/reproducibility.md), open `rfem_500_experiments/bert_rfem_500/`. Start with `python src/generate.py --help` and the smoke selection. The full evaluation also needs the earlier SHAP outputs.

[Browse the plots, tables and full downloads](results/)
