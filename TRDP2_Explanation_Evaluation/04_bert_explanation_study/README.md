# Why does RFEM behave differently on BERT?

We started with two implementations on ten sentences. The differences in the word rankings led us to test the threshold statistics, then to look at the attention values and the vectors being passed between tokens.

| Study | Question |
|---|---|
| [01. Implementation comparison](01_rfem_implementation_comparison/) | Where do the original pipelines differ? |
| [02. Content statistics](02_content_statistics_ablation/) | What happens when only the statistics region changes? |
| [03. Threshold sweep](03_rfem_k_sweep/) | How sensitive are the rankings to K? |
| [04. Special tokens](04_special_token_ablation/) | Does excluding special tokens from the statistics improve masking scores? |
| [05. SST-2](05_rfem_sst2/) | Does the pattern persist across the full validation split? |
| [06. AG News](06_rfem_agnews/) | What happens on a four-class task? |
| [07. Embeddings and attention](07_embedding_and_attention_analysis/) | Do large attention weights imply large vector contributions? |
| [08. Kernel SHAP](08_kernel_shap/) | How does a perturbation-based ranking perform under the same evaluation? |
| [09. absLRP](09_abslrp/) | How do relevance propagation and Gradient × Input compare? |
| [10. Combined evaluation](10_combined_evaluation/) | Which methods separate insertion and deletion most clearly? |

The [reference files](references/) are preserved as supplied. The original loader handles the indentation of the supplied Meghna implementation in memory. Do not import that file directly. The shared notebooks and scripts use the prepared folder layout described in [reproducibility](../../docs/reproducibility.md).

[Browse results by study](../../docs/results.md)
