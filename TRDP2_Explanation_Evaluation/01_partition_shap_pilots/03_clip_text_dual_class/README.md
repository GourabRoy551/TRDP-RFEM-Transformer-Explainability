# CLIP text as a zero-shot sentiment classifier

We averaged normalized CLIP text embeddings within each [prompt set](prompts.json), normalized the two prototypes, and compared each review with both. These scores are cosine similarities. Their scale differs from BERT logits, so we compare word rankings across the two models.

In the [prepared workspace](../../../docs/reproducibility.md), open `clip_text_shap/`. Run `run_clip_text_shap.bat` after the BERT dual-class pilot.

[Browse the plots, tables and full downloads](results/)
