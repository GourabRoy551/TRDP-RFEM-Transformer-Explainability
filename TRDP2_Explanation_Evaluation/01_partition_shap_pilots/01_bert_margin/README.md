# BERT sentiment margin

A word can raise both class logits. We therefore started with their difference. A positive contribution pushes the decision towards positive sentiment. The base value plus the token contributions should recover the original margin. The code checks this before aggregating WordPieces into words.

In the [prepared workspace](../../../docs/reproducibility.md), open `bert_shap/`. Run `run_qualitative_shap.bat`. The ten inputs are in [sentences.csv](data/sentences.csv).

[Browse the plots, tables and full downloads](results/)
