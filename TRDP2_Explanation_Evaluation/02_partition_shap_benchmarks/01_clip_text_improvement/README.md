# Choosing the CLIP text setup

We wanted to separate the effect of the sentiment classifier from the effect of the explanation method. CLIP stays frozen throughout. Only the linear head in part 4 is trained.

| Part | Question | Entry point |
|---|---|---|
| 1 | Does explaining the margin directly agree with subtracting the class explanations? | [run_part1.py](src/run_part1.py) |
| 2 | How sensitive are the predictions to prompt wording? | [run_part2.py](src/run_part2.py) |
| 3 | What changes when a whole word is the masking unit? | [run_part3.py](src/run_part3.py) |
| 4 | How well does a linear classifier work on frozen embeddings? | [run_part4.py](src/run_part4.py) |
| 5 | Are the word rankings stable at 500, 1,000 and 2,000 evaluations? | [run_part5.py](src/run_part5.py) |
| 6 | How do the two CLIP classifiers compare on the held-out set? | [run_part6.py](src/run_part6.py) |
| 7 | Where do the explanations agree with BERT? | [run_part7.py](src/run_part7.py) |

The pilot has 20 examples. Budget selection uses a different 40-sentence development set. The final 500 examples enter in part 6.

In the [prepared workspace](../../../docs/reproducibility.md), open `clip_text_shap_improved/`. Use `python scripts/prepare_datasets.py` with the local SST-2 files, then run the parts in order. The saved [prompt choice](configs/frozen_prompt_manifest.json) and [budget](configs/frozen_shap_budget_manifest.json) are included.

[Browse the plots, tables and full downloads](results/)
