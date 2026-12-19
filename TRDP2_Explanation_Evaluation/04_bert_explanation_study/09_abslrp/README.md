# absLRP on BERT

We implemented relevance propagation for BERT and compared the contrastive and target-only versions with Gradient × Input. The separate mosaic experiment asks whether an explanation concentrates on the text associated with the target class.

- [BERT implementation](src/bert_abslrp.py) and [propagation rules](src/primitive_rules.py)
- [Method details](METHOD_NOTES.md) with paths relative to the prepared workspace
- [Mosaic construction and evaluation](experiments/mosaic_evaluation/)
- [Focus scores](results/mosaics/ABS_focus.csv)

For the optional check of individual operations, we used [the authors' reference implementation](https://github.com/davor10105/relative-absolute-magnitude-propagation/tree/130e4e14cdae2da07dae7da5941f09988294d775).

In the [prepared workspace](../../../docs/reproducibility.md), open `RFEM_BERT_explanation_study/abslrp_bert/`. The scripts run from the study root as `python abslrp_bert/code/<script>.py`. The stage order is documented in the reproduction guide.

[Browse the plots, tables and full downloads](results/)
