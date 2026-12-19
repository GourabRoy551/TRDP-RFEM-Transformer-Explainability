# Evaluate the text explanations

This stage re-scores masked sentences using saved SHAP rankings. The reference rationale is derived from SST phrase sentiment. It is a lexical proxy, so we keep its F1 separate from the model-response metrics.

In the [prepared workspace](../../../../docs/reproducibility.md), open `bert_clip_shap_faithfulness_metrics/`. Supply the original SST files and run `python src/run_metrics.py` after the SHAP stage.
