# Plots and saved results

[TRDP I release](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/tag/trdp1-results-v1) · [TRDP II release](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/tag/results-v1) · [Study index](experiment_index.md)

## TRDP I · RFEM foundations

We rendered 188 previews from the saved PDF figures. The ten ZIPs contain 5,245 original single-page figures, 25 measurement tables and two completed-run configurations. Counts include earlier exports and repeated views. The [plot source table](../TRDP1_RFEM_Foundations/plot_sources.csv) connects each preview to its source and SHA-256 digest.

| Gallery | Previews | Original files | Download |
|---|---:|---:|---|
| [Original · BERT](../TRDP1_RFEM_Foundations/01_original_rfem/results/bert/) | 15 | 460 | [ZIP · 8.1 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/01-original-rfem-bert.zip) |
| [Original · CLIP text](../TRDP1_RFEM_Foundations/01_original_rfem/results/clip_text/) | 15 | 420 | [ZIP · 7.2 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/01-original-rfem-clip-text.zip) |
| [Original · CLIP vision](../TRDP1_RFEM_Foundations/01_original_rfem/results/clip_vision/) | 15 | 680 | [ZIP · 95.5 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/01-original-rfem-clip-vision.zip) |
| [Sink-aware · BERT](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/results/bert/) | 15 | 460 | [ZIP · 8.1 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-bert.zip) |
| [Sink-aware · CLIP text](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/results/clip_text/) | 15 | 420 | [ZIP · 7.2 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-clip-text.zip) |
| [Sink-aware · CLIP vision](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/results/clip_vision/) | 15 | 680 | [ZIP · 94.8 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-clip-vision.zip) |
| [Gradient-weighted · BERT](../TRDP1_RFEM_Foundations/03_gradient_weighted_rfem/results/bert/) | 15 | 470 | [ZIP · 8.4 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/03-gradient-weighted-bert.zip) |
| [SST-2 sink analysis](../TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/results/) | 72 | 85 | [ZIP · 25.4 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/04-sst2-sink-analysis-10k.zip) |
| [BERT variants and faithfulness](../TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/results/) | 11 | 25 | [ZIP · 38.0 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/05-bert-variants-faithfulness-10k.zip) |
| Earlier exports and presentation figures | 0 | 1,572 | [ZIP · 105.4 MiB](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/historical-figures.zip) |

[Search the file index](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/file-index.csv) · [Verify the downloads](trdp1-results-sha256.txt) · [Download checksums](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/SHA256SUMS.txt)

The historical archive preserves the earlier folder names. In particular, `figs_pdf_clip_eos` contains saved figures without a separate surviving pipeline script. We kept these apart from the seven main sets of visualizations. The two configurations use project-relative paths.

## TRDP II · Explanation evaluation

The 21 galleries have 824 plots. The original `results-v1` release predates the combined layout. Its file index uses `experiments/` for the folder now called `TRDP2_Explanation_Evaluation/`. The files inside those archives are unchanged.

For the main BERT result, start with the [ten-method comparison](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/results/). For a specific image, search the [COCO index](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/results/coco_index.csv).

### Partition SHAP pilots

| Study | Plots on GitHub | Numerical results |
|---|---:|---|
| [BERT margin](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/results/) | [11](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/results/sentence_summary.csv) |
| [BERT dual class](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/02_bert_dual_class/results/) | [105](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/02_bert_dual_class/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/02_bert_dual_class/results/margin_comparison.csv) |
| [CLIP text](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/03_clip_text_dual_class/results/) | [108](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/03_clip_text_dual_class/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/03_clip_text_dual_class/results/bert_clip_ranking_comparison.csv) |
| [CLIP vision pilot](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/04_clip_vision/results/) | [57](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/04_clip_vision/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/04_clip_vision/results/summary_table.csv) |

### Partition SHAP benchmarks

| Study | Plots on GitHub | Numerical results |
|---|---:|---|
| [CLIP text design](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/01_clip_text_improvement/results/) | [48](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/01_clip_text_improvement/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/01_clip_text_improvement/results/part7_final_comparison/final_model_performance.csv) |
| [Whole-word SHAP on SST-2](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/results/) | [26](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/results/faithfulness/comparison_table.csv) |
| [CLIP vision on COCO](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/results/) | [24](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/results/summary_table.csv) |

### SHAP versus RFEM

| Study | Plots on GitHub | Numerical results |
|---|---:|---|
| [BERT RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/01_bert/results/) | [25](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/01_bert/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/01_bert/results/summary_by_k.csv) |
| [CLIP text RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/02_clip_text/results/) | [26](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/02_clip_text/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/02_clip_text/results/summary_by_k.csv) |
| [CLIP vision RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/03_clip_vision/results/) | [15](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/03_clip_vision/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/03_clip_vision/results/summary_by_k.csv) |
| [SHAP and RFEM, paired](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/04_comparison/results/) | [29](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/04_comparison/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/04_comparison/results/paired_comparisons.csv) |

### BERT explanation study

| Study | Plots on GitHub | Numerical results |
|---|---:|---|
| [Two RFEM implementations](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/01_rfem_implementation_comparison/results/) | [11](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/01_rfem_implementation_comparison/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/01_rfem_implementation_comparison/results/summary.csv) |
| [Content statistics](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/results/) | [21](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/results/summary_by_sentence_and_k.csv) |
| [Threshold sweep](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/03_rfem_k_sweep/results/) | [20](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/03_rfem_k_sweep/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/03_rfem_k_sweep/results/summary_by_comparison_sentence_and_k.csv) |
| [Special-token ablation](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/04_special_token_ablation/results/) | [11](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/04_special_token_ablation/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/04_special_token_ablation/results/faithfulness_summary.csv) |
| [SST-2 validation](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/05_rfem_sst2/results/) | [140](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/05_rfem_sst2/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/05_rfem_sst2/results/comparison/all_methods_summary.csv) |
| [AG News evaluation](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/06_rfem_agnews/results/) | [108](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/06_rfem_agnews/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/06_rfem_agnews/results/our_rfem/metric_summary.csv) |
| [Embeddings and attention](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/07_embedding_and_attention_analysis/results/) | [8](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/07_embedding_and_attention_analysis/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/07_embedding_and_attention_analysis/results/D_summary_both.csv) |
| [Kernel SHAP](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/08_kernel_shap/results/) | [2](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/08_kernel_shap/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/08_kernel_shap/results/sst2/metric_summary.csv) |
| [absLRP and mosaics](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/09_abslrp/results/) | [18](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/09_abslrp/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/09_abslrp/results/mosaics/ABS_focus.csv) |
| [Ten-method BERT comparison](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/results/) | [11](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/results/plots/) | [Table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/results/ten_methods/ABS_main_table_sst2.csv) |

## Download the TRDP II outputs

The 33 ZIP files contain 37,960 saved files. A PNG and its vector PDF count as two files. The [file index](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/file-index.csv) lists each archive, study, original result path, size and SHA-256 digest. The [archive checksums](results-sha256.txt) cover every ZIP and both indexes. Each ZIP also has a CONTENTS.csv file.

The figures include the actual plotted examples. The original image collections, model weights, training caches, reports and LaMa experiments are outside this release. Personal home directories in text metadata are replaced with `__HOME__`. Earlier attempts and smoke runs have their own run names. They should not be pooled with the final sample.

To inspect a Plotly figure, extract the archive before opening the HTML file so that the local JavaScript file stays beside it. For long paths on Windows, extract into a short directory.

### Pilots

| Download | Size | Files |
|---|---:|---:|
| [All four SHAP pilots](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/01-shap-pilots.zip) | 143.3 MiB | 741 |

### Text and image benchmarks

| Download | Size | Files |
|---|---:|---:|
| [Review sheets and boxes, pages 001 to 010](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-boxes-001-010.zip) | 241.4 MiB | 260 |
| [Review sheets and boxes, pages 011 to 020](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-boxes-011-020.zip) | 247.2 MiB | 260 |
| [Insertion, deletion and pointing plots](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-metrics.zip) | 316.6 MiB | 82 |
| [Patch overview sheets for all 500 images](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-overviews.zip) | 406.5 MiB | 40 |
| [COCO plots, evaluation rows 001 to 050](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-001-050.zip) | 196.9 MiB | 500 |
| [COCO plots, evaluation rows 051 to 100](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-051-100.zip) | 207.7 MiB | 500 |
| [COCO plots, evaluation rows 101 to 150](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-101-150.zip) | 201.3 MiB | 500 |
| [COCO plots, evaluation rows 151 to 200](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-151-200.zip) | 209.1 MiB | 500 |
| [COCO plots, evaluation rows 201 to 250](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-201-250.zip) | 200.1 MiB | 500 |
| [COCO plots, evaluation rows 251 to 300](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-251-300.zip) | 206.5 MiB | 500 |
| [COCO plots, evaluation rows 301 to 350](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-301-350.zip) | 213.1 MiB | 500 |
| [COCO plots, evaluation rows 351 to 400](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-351-400.zip) | 206.8 MiB | 500 |
| [COCO plots, evaluation rows 401 to 450](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-401-450.zip) | 203.9 MiB | 500 |
| [COCO plots, evaluation rows 451 to 500](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-plots-451-500.zip) | 213.5 MiB | 500 |
| [COCO summary figures and mean patch plots](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-summary.zip) | 9.8 MiB | 30 |
| [COCO scores, per-image SHAP arrays and checks](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-coco-values.zip) | 83.7 MiB | 1,102 |
| [CLIP design and the 500-sentence benchmark](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/02-text-benchmarks.zip) | 42.8 MiB | 248 |

### Paired RFEM comparisons

| Download | Size | Files |
|---|---:|---:|
| [All RFEM runs and paired comparisons](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/03-shap-vs-rfem.zip) | 76.0 MiB | 1,774 |

### BERT studies

| Download | Size | Files |
|---|---:|---:|
| [AG News per-article relevance and perturbation records](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-abslrp-agnews.zip) | 147.2 MiB | 8,028 |
| [Mosaics, examples, pilot, figures and ten-method tables](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-abslrp-diagnostics.zip) | 54.5 MiB | 3,213 |
| [SST-2 per-sentence relevance and perturbation records](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-abslrp-sst2.zip) | 63.8 MiB | 7,000 |
| [AG News figures for our RFEM](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-agnews-figures.zip) | 285.5 MiB | 3,228 |
| [AG News figures for Meghna's RFEM](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-agnews-meghna-figures.zip) | 108.8 MiB | 968 |
| [AG News values and perturbation records for Meghna's RFEM](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-agnews-meghna-values.zip) | 116.2 MiB | 198 |
| [AG News values and perturbation records for our RFEM](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-agnews-values.zip) | 226.6 MiB | 200 |
| [Embedding analysis, Kernel SHAP and the seven-method tables](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-embeddings-kernel-shap.zip) | 182.7 MiB | 408 |
| [Implementation comparison and threshold ablations](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-rfem-ablations.zip) | 36.6 MiB | 84 |
| [SST-2 paired comparisons, ablations and example figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-sst2-comparison.zip) | 63.5 MiB | 84 |
| [SST-2 figures for our RFEM](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-sst2-figures.zip) | 159.4 MiB | 1,628 |
| [SST-2 figures for Meghna's RFEM](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-sst2-meghna-figures.zip) | 115.4 MiB | 678 |
| [SST-2 early pilot figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-sst2-pilot-figures.zip) | 214.7 MiB | 2,240 |
| [SST-2 values and perturbation records for both implementations](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/results-v1/04-sst2-values.zip) | 159.4 MiB | 466 |
