# Comparing the ten BERT explanations

The first seven methods were evaluated before the absLRP extension. The [combination script](src/step6_combined.py) reconstructs those rows and adds contrastive absLRP, target-only absLRP and Gradient × Input.

| Dataset | Original seven methods | All ten methods | Paired comparisons |
|---|---|---|---|
| SST-2 | [Seven](results/seven_methods/ALL_main_table_sst2.csv) | [Ten](results/ten_methods/ABS_main_table_sst2.csv) | [Paired](results/ten_methods/ABS_paired_sst2.csv) |
| AG News | [Seven](results/seven_methods/ALL_main_table_agnews.csv) | [Ten](results/ten_methods/ABS_main_table_agnews.csv) | [Paired](results/ten_methods/ABS_paired_agnews.csv) |

Run `python tools/compare_bert.py` from the repository root to verify the shared rows and print the saved comparison. No model is loaded. Each row has its own eligible set. For a method-to-method claim, use the matched examples in the paired tables.

[Browse the plots, tables and full downloads](results/)
