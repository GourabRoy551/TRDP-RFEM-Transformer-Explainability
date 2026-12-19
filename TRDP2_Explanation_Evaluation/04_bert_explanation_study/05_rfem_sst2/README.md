# BERT on SST-2

The main split contains all 872 validation sentences. Each implementation has its own notebook and both use the same evaluation functions.

1. [Our RFEM and attention baselines](notebooks/01_our_rfem.ipynb)
2. [Meghna's RFEM](notebooks/02_meghna_rfem.ipynb)
3. [Comparison and intermediate ablations](notebooks/03_comparison.ipynb)

The [comparison table](results/comparison/all_methods_summary.csv) includes the eligible counts. Some methods yield constant scores, which makes the word order uninformative.

In the [prepared workspace](../../../docs/reproducibility.md), open `RFEM_BERT_explanation_study/bert_rfem_from_zero/`. Open the notebooks in their numbered subfolders using the rfem kernel. The last notebook is under `comparison/`.

[Browse the plots, tables and full downloads](results/)
