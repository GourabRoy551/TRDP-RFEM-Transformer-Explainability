# TRDP II | RFEM for text explanations

[Project home](../) · [Experiment index](../docs/experiment_index.md) · [Results and downloads](../docs/results.md)

In [TRDP I](../TRDP1_RFEM_Foundations/), we tried RFEM on BERT and both CLIP encoders. In the second semester, we wanted to answer one question. **If a word gets a high RFEM score, does BERT actually rely on it for its prediction?**

We started with ten movie reviews. One of them was *“It's a bit slow at times but the performances are outstanding.”* A ranking that puts *slow* and *outstanding* near the top looks reasonable. But those words point in different directions. We wanted to see what happened to the prediction when we masked the words the method ranked first.

That led us to compare our RFEM with Meghna's implementation, look at how special tokens affect the threshold, and trace how BERT mixes information across tokens. We then repeated the evaluation on AG News to see whether the same pattern held for topic classification.

## What we found

Our RFEM was designed for Vision Transformers. In these experiments, it did not transfer well to BERT. On both datasets, even the raw attention baseline produced a larger separation between the insertion and deletion curves. Kernel SHAP gave the largest separation among the ten methods we tested.

| Method | SST-2 | AG News |
|---|---:|---:|
| Our RFEM, K = 0 | −0.041 | 0.024 |
| Meghna's RFEM | 0.149 | 0.246 |
| Raw attention | 0.213 | 0.263 |
| Norm-weighted attention | 0.225 | 0.269 |
| Kernel SHAP | 0.596 | 0.618 |

The score is **insertion AUC minus deletion AUC**. We kept the original predicted class fixed. A good ranking should bring its probability back quickly when important words are restored and make it drop quickly when they are removed.

These are method-level means under the BERT `[MASK]` protocol. On SST-2, some rankings were empty or constant, or had only one eligible word. Our RFEM had 849 usable cases out of 872, compared with 870 for Kernel SHAP. All ten methods used the same 1,000 AG News texts. The [full tables and paired comparisons](04_bert_explanation_study/10_combined_evaluation/) give the counts and uncertainty for each comparison.

## Browse the plots

![Insertion AUC minus deletion AUC for BERT on SST-2 and AG News](04_bert_explanation_study/10_combined_evaluation/results/plots/R1_main_delta.png)

We kept the plots next to the tables for each study. The [results index](../docs/results.md) links to the word-level explanations, attention matrices, patch heatmaps and evaluation curves. To follow one example, open [S9 on SST-2](04_bert_explanation_study/05_rfem_sst2/results/plots/our_rfem/S9/) or [D1 on AG News](04_bert_explanation_study/06_rfem_agnews/results/plots/our_rfem/D1/).

The [full results release](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/tag/results-v1) has the per-example outputs, intermediate arrays and full-resolution plots. The [COCO index](02_partition_shap_benchmarks/03_clip_vision_coco_500/results/coco_index.csv) tells you which download contains each image ID.

## Where to start

If you're here for RFEM on BERT, we suggest starting with [the two implementations](04_bert_explanation_study/01_rfem_implementation_comparison/) and then opening [the SST-2 notebooks](04_bert_explanation_study/05_rfem_sst2/notebooks/).

| Folder | What we used it for |
|---|---|
| [01 · Partition SHAP pilots](01_partition_shap_pilots/) | Work through individual sentences, class scores and image patches. |
| [02 · Partition SHAP benchmarks](02_partition_shap_benchmarks/) | Test prompt choice, word masking and a linear classifier on frozen CLIP embeddings, then evaluate 500 SST-2 sentences and 500 COCO images. |
| [03 · SHAP vs RFEM](03_shap_vs_rfem_500/) | Compare both methods on the same examples at four RFEM thresholds. |
| [04 · BERT explanation study](04_bert_explanation_study/) | Examine the RFEM implementation, embeddings, attention, Kernel SHAP and absLRP on SST-2 and AG News. |

We kept the CLIP experiments here because they connect the original vision work with the text experiments. The CLIP vision target is image embedding similarity. The BERT study uses predicted-class probability. Their scores answer different questions.

## Check the results

From the repository root, run the following with Python 3.11. It reads the saved tables, checks that the original seven methods retained their scores in the ten-method comparison, and prints both datasets. It needs no model downloads or GPU.

```bash
python tools/compare_bert.py
```

To run the experiment code, first create a working copy. Several of the experiments read outputs from earlier stages, and this command sets up the paths they expect.

```bash
python tools/prepare_workspace.py --name local
```

The working files go into `.runs/local/`. The original inputs and numerical results in this folder stay separate. Full runs need the relevant datasets and model checkpoints. The [reproduction guide](../docs/reproducibility.md) lists the run order, required inputs and checks that can be run offline.

[Experiment index](../docs/experiment_index.md) · [Datasets](../docs/datasets.md) · [Metrics](../docs/evaluation_metrics.md) · [Environment](../docs/environment_setup.md)
