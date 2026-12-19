# Where to compute the threshold statistics

Both runs start from our original RFEM. Only the cells used to estimate the head mean and standard deviation change. One version uses the full rollout matrix and the other uses the content-to-content block. The filtering rule and readout stay fixed.

In the [prepared workspace](../../../docs/reproducibility.md), open `RFEM_BERT_explanation_study/controlled_content_statistics_ablation/`. Use `run_experiment.ps1` for K = 0 and `run_k_sweep.ps1` for the sweep.

[Browse the plots, tables and full downloads](results/)
