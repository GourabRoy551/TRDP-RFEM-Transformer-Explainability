# BERT variants and faithfulness on 10,000 training examples

We compared last-layer attention, standard rollout, sink-aware RFEM and gradient-weighted RFEM. Both RFEM variants were evaluated at four K values. Each method setting has 10,000 AUC measurements.

[All plots and tables](results/) · [Faithfulness summary](results/tables/faithfulness_summary.csv) · [By masking fraction](results/aopc/aopc_by_fraction.csv) · [AUC summary](results/insertion_deletion/auc_summary.csv)

| Method | Insertion AUC | Deletion AUC |
|---|---:|---:|
| Last-layer attention | 0.8700 | 0.6846 |
| Standard rollout | 0.7879 | 0.7686 |
| Sink-aware RFEM, K = 0 | 0.7902 | 0.7675 |
| Gradient-weighted RFEM, K = 0 | 0.7908 | 0.7656 |

These four rows show the two baselines and the lowest K setting. The linked table includes the other thresholds. The original prediction determines the gradient target. This experiment ranks token positions on SST-2 training rows. The later BERT comparison ranks words on validation or test data.

[Analysis code](code/bert_variants_analysis.py) · [Run configuration](configs/bert_variants_sa_gw_aopc_10k.json) · [Run instructions](../../docs/reproducibility.md#trdp-i) · [Windows launchers](scripts/) · [TRDP I](../)
