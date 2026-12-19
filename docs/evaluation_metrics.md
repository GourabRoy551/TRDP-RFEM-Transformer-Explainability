# How we evaluated the explanations

## TRDP I measurements

- **Special-token share** is the fraction of total readout-row relevance assigned to special tokens. **Content survival** is the fraction of eligible content positions with nonzero relevance. A position can survive and still receive very little weight.
- **Comprehensiveness** measures the drop in the original predicted class probability after masking the highest-ranked positions. **Sufficiency** measures the drop when only those content positions are retained. The variants study records both at 10%, 20%, 30% and 50%.
- The [variants study](../TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/results/) integrates insertion and deletion curves over those fractions plus their endpoints. Its unit is a content token on an SST-2 training example. TRDP II uses different samples and, in the final BERT comparison, whole words. Keep the tables separate.

## BERT insertion and deletion

We fix the class to the one BERT predicted on the original input. For deletion, we mask words from the top of a ranking downwards. For insertion, we start with eligible words masked and restore them in the same order. A word with several WordPieces is changed as one unit. Punctuation and special tokens stay outside the ranking.

| Quantity | Interpretation |
|---|---|
| Deletion AUC | Lower means that removing the first words reduces the original class probability sooner. |
| Insertion AUC | Higher means that restoring the first words recovers the probability sooner. |
| ΔAᶠ = IAUC − DAUC | A larger gap means the two curves separate more under this masking protocol. |

The combined tables include the number of usable rankings per method. Empty or constant maps and single-word inputs can make a ranking uninformative. Use the paired tables when comparing two methods on their common eligible inputs. The [saved analysis](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/10_combined_evaluation/) keeps SST-2 and AG News separate.

## Partition SHAP on text

We checked whether the base value plus the contributions reconstructs each output. This is an additivity check. It does not tell us whether the highest-ranked words are the most influential under a different intervention.

The 500-sentence experiment explains NEG, POS and their difference. BERT produces logits. Zero-shot CLIP produces cosine similarities to prompt prototypes. We compare rankings across models because the units differ.

- **Comprehensiveness** measures the drop after removing the top-ranked words.
- **Sufficiency** measures the gap after keeping only those words. Smaller is better.
- **Deletion AOPC** averages the score change under successive removals.
- **Rationale precision, recall and F1** compare selected words with an SST lexical proxy. These are not human-written sentence rationales.

The [text metric settings](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/faithfulness_metrics/config.json) define the fractions, normalization and exclusions. These measures differ from the predicted-class probability curves in the later BERT study.

## CLIP vision

The target is the cosine similarity between the original and perturbed image embeddings. The 224 by 224 crop has 49 patches. Deletion replaces patches with blur and insertion restores the original content. Pointing accuracy asks whether the strongest patch points inside a target box. We keep strict and 15-pixel-tolerance results separate.

## Text mosaics

Focus measures how much of the explanation falls in the part of a concatenated text assigned to the target. For SST-2 the two orders of the same pair are related observations. The [Focus table](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/09_abslrp/results/mosaics/ABS_focus.csv) gives input counts, defined scores, bootstrap units and chance levels.
