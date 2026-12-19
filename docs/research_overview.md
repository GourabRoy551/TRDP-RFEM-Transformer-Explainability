# One review across two semesters

We used sentence S3 to see how each method explained the same prediction.

> It's a bit slow at times but the performances are outstanding.

The sentence has both criticism and praise. BERT’s positive probability was approximately 0.999 in the [margin pilot](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/results/sentence_summary.csv).

## 1. Which tokens survive thresholding?

With our original BERT implementation, the top bars at K = 0 were *a* and *the*. At K = 1 none of the displayed tokens survived.

![Original BERT RFEM for S3](../TRDP1_RFEM_Foundations/01_original_rfem/results/bert/plots/S3_k_sweep.png)

We tried computing the threshold from the CLS row while leaving out the special-token columns. The sink-aware version also retained the original values above the threshold. Six positions survived at K = 1.

![Sink-aware BERT RFEM for S3](../TRDP1_RFEM_Foundations/02_sink_aware_rfem/results/bert/plots/S3_k_sweep.png)

The later [controlled threshold experiment](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/02_content_statistics_ablation/) held the filtering rule fixed to isolate the effect of the statistics.

## 2. Which words push the score in each direction?

In the SHAP pilot, the target was the positive logit minus the negative logit. The largest positive contribution came from *outstanding* (+3.75) and the largest negative one from *slow* (−1.02).

![Signed Partition SHAP contributions for S3](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/results/plots/S3/S3_SHAP_word_bar.png)

RFEM reports nonnegative relevance. The SHAP bars show signed contributions to a particular target. Their numerical scales differ.

## 3. What changes when a word is hidden?

We first measured what happened when we changed token positions on [10,000 SST-2 training rows](../TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/). In the second semester, we repeated the broader comparison with whole words on [SST-2 validation and AG News test examples](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/). We kept the original predicted class fixed so the score always referred to the same decision.

The [CLIP vision study](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/) asks a different question about similarity to the original image embedding. We kept its patch results separate from the classification tables.

[Research index](experiment_index.md) · [Measurement details](evaluation_metrics.md) · [Project home](../)
