# Whole-word Kernel SHAP

Each coalition keeps a subset of words. The remaining WordPieces are replaced with the BERT mask token. The target stays fixed at the probability of the original predicted class. This differs from the margin used in the earlier Partition SHAP study.

The [estimator](src/kshap_core.py) is implemented in NumPy. The [combined evaluation](src/kshap_combined.py) joins the new scores with the earlier baselines.

In the [prepared workspace](../../../docs/reproducibility.md), open `RFEM_BERT_explanation_study/bert_rfem_agnews/04_kernel_shap/`. Start with `python kshap_cputest.py` in the configured environment. The full evaluation uses saved model and split metadata.

[Browse the plots, tables and full downloads](results/)
