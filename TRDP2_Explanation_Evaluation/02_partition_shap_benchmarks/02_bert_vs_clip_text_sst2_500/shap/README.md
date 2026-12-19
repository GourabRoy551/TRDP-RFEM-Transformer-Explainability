# Generate the text explanations

The pipeline checks the frozen input order and prompt selection, validates whole-word masking, then saves resumable explanation records. The entry point is [run_experiment.py](src/run_experiment.py).

In the [prepared workspace](../../../../docs/reproducibility.md), open `bert_clip_partition_shap_500/`. Start with `python src/run_experiment.py --stage prepare`. See the reproduction guide for subsequent stages.
