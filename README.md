# RFEM and transformer explainability

**Tutored Research and Development Project I & II** · BERT · CLIP text · CLIP vision

*“It’s a bit slow at times but the performances are outstanding.”*

I kept coming back to this review during both semesters. BERT classified it as positive. In our first RFEM run, increasing the threshold to K = 1 left no highlighted words. When I later used Partition SHAP on the same sentence, *outstanding* pushed the prediction towards positive and *slow* pushed it the other way.

That difference got me interested in a question I could test. **If I hide the words an explanation ranks first, how much does the model’s prediction change?**

[Follow this example](docs/research_overview.md) · [Browse all experiments](docs/experiment_index.md) · [Plots and downloads](docs/results.md) · [Run the code](docs/reproducibility.md)

## Two semesters of experiments

| | What we studied | Where to start |
|---|---|---|
| [TRDP I · RFEM foundations](TRDP1_RFEM_Foundations/) | We adapted RFEM to BERT and CLIP, investigated attention sinks and evaluated two variants on 10,000 SST-2 training examples. | [Original pipelines](TRDP1_RFEM_Foundations/01_original_rfem/) · [Sink analysis](TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/results/) · [Faithfulness](TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/results/) |
| [TRDP II · Explanation evaluation](TRDP2_Explanation_Evaluation/) | I compared RFEM with SHAP on text and image patches, then studied ten ways to explain BERT predictions on SST-2 and AG News. | [Paired study](TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/) · [BERT comparison](TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/results/) |

## What I found

In the first semester’s [10,000-example analysis](TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/results/tables/rfem_k_summary.csv), special tokens received an average of **92.6%** of the relevance at K = 0. Changing how we estimated the threshold let more words survive. I still needed to check whether those words mattered to the prediction.

In the second semester, I masked and restored whole words while tracking the probability of the original predicted class. Under this protocol, our RFEM did not transfer well to BERT. Kernel SHAP produced the largest gap between the insertion and deletion curves on both datasets.

![BERT insertion AUC minus deletion AUC for ten explanation methods on SST-2 and AG News](TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/results/plots/R1_main_delta.png)

The plot shows method-level averages. On SST-2, our RFEM had 849 usable rankings out of 872 and Kernel SHAP had 870. All ten methods used the same 1,000 AG News examples. The [full comparison](TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/) includes exclusions and paired results.

## Explore the saved runs

The [results index](docs/results.md) links to the galleries and individual downloads. I kept summary tables and selected figures beside the code. Each release includes a searchable file index and SHA-256 checksums.

| Release | Contents |
|---|---|
| [TRDP I](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/tag/trdp1-results-v1) | 5,272 saved outputs in 10 ZIPs, including original PDF figures, per-head metrics and perturbation scores |
| [TRDP II](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/tag/results-v1) | 37,960 saved outputs in 33 ZIPs, including word and patch explanations, per-example arrays and the COCO index |

## Check the results locally

From the repository root, these commands use only the Python standard library. The first checks the saved BERT scores. The second prepares an isolated working copy for both semesters under `.runs/local/`.

```bash
python tools/compare_bert.py
python tools/prepare_workspace.py --name local
```

The [reproduction guide](docs/reproducibility.md) explains how to supply the datasets, run the tests and select an experiment.

[RFEM method](docs/rfem_methodology.md) · [Implementation differences](docs/implementation_variants.md) · [Datasets](docs/datasets.md) · [Evaluation metrics](docs/evaluation_metrics.md) · [Environment](docs/environment_setup.md)
