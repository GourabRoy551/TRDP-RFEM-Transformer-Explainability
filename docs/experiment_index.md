# Experiment index

[Follow review S3 across both semesters](research_overview.md) · [Plots and tables](results.md) · [Run instructions](reproducibility.md)

## TRDP I · RFEM foundations

| Experiment | Inputs and purpose |
|---|---|
| [1. Original RFEM](../TRDP1_RFEM_Foundations/01_original_rfem/) | Ten sentences and ten images. Compare BERT, CLIP text and CLIP vision with last-layer attention and rollout. |
| [2. Sink-aware filtering](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/) | Revisit each encoder with a threshold based on selected positions of the readout row. |
| [3. Gradient-weighted heads](../TRDP1_RFEM_Foundations/03_gradient_weighted_rfem/) | Use the supplied sentiment label to weight BERT attention heads. |
| [4. Attention sinks at scale](../TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/) | Measure special-token dominance and content survival across 10,000 SST-2 training rows. |
| [5. BERT variants and faithfulness](../TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/) | Evaluate sink-aware and gradient-weighted RFEM on those same rows. |

The [unweighted BERT notebook](../TRDP1_RFEM_Foundations/notebooks/bert_unweighted_rfem_examples.ipynb) walks through five examples.

## TRDP II · Explanation evaluation

The four groups below contain 21 studies, from individual examples to the ten-method BERT comparison.

### 1. [Partition SHAP pilots](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/)

| Study | Scope |
|---|---|
| [BERT sentiment margin](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/) | 10 examples. Explain the positive logit minus the negative logit. |
| [BERT dual-class explanations](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/02_bert_dual_class/) | 20 examples. Explain each class separately. |
| [CLIP text as a zero-shot sentiment classifier](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/03_clip_text_dual_class/) | 20 examples. Compare prompt-based CLIP scores with BERT. |
| [CLIP vision pilot](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/04_clip_vision/) | 10 images. Score patch rankings and pointing accuracy. |

### 2. [Partition SHAP benchmarks](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/)

| Study | Scope |
|---|---|
| [Choosing the CLIP text setup](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/01_clip_text_improvement/) | 7 stages. Select prompts, fit a linear head and test ranking stability. |
| [Whole-word Partition SHAP on SST-2](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/) | 500 balanced sentences. Compare whole-word explanations and faithfulness. |
| [CLIP vision on 500 COCO images](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/) | 500 selected COCO images. Measure deletion, insertion and localization. |

### 3. [Comparing Partition SHAP with RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/)

| Study | Scope |
|---|---|
| [BERT RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/01_bert/) | Compare the original filter with the value-preserving sensitivity variant. |
| [CLIP text RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/02_clip_text/) | Use the end-of-text token and the same whole-word units as SHAP. |
| [CLIP vision RFEM](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/03_clip_vision/) | Evaluate 49 patches with the same crop and boxes as the COCO benchmark. |
| [Paired comparisons](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/04_comparison/) | Join by sample ID and compare all four K values. |

### 4. [Why does RFEM behave differently on BERT?](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/)

| Study | Scope |
|---|---|
| [Two RFEM implementations on the same sentences](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/01_rfem_implementation_comparison/) | Compare our RFEM with the supplied implementation at K = 0. |
| [Where to compute the threshold statistics](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/) | Change only the cells used to estimate each threshold. |
| [RFEM threshold sweep](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/03_rfem_k_sweep/) | Sweep K in both full pipelines and in the controlled ablation. |
| [Special-token ablation](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/04_special_token_ablation/) | Rank words with three implementations, then mask or retain the highest-ranked words. |
| [BERT on SST-2](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/05_rfem_sst2/) | Evaluate the validation split and examine the differences between the implementations. |
| [BERT on AG News](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/06_rfem_agnews/) | Repeat the study with a four-class classifier and a balanced test sample. |
| [BERT embeddings and attention](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/07_embedding_and_attention_analysis/) | Reconstruct embeddings and compare attention weights with contribution norms. |
| [Whole-word Kernel SHAP](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/08_kernel_shap/) | Evaluate whole-word Kernel SHAP for the original predicted class. |
| [absLRP on BERT](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/09_abslrp/) | Compare both absLRP variants and Gradient x Input. Evaluate text mosaics. |
| [Comparing the ten BERT explanations](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/) | Verify the seven baselines and compare all ten methods on both datasets. |
