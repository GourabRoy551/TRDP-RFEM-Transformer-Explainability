# CLIP vision on 500 COCO images

We kept the same embedding target and patch geometry as the image pilot. The [dataset manifest](data/dataset_manifest.csv) describes the 5,000 candidates. Only the records in [images.csv](data/images.csv) are evaluated.

- [Dataset preparation](dataset_preparation/) selects and validates the input images.
- [Annotation review](annotation_review/) keeps the box coordinates, validation code and review notebook.
- [Partition SHAP](shap/) generates the patch values.
- [Metrics](faithfulness_metrics/) evaluates perturbation curves and pointing accuracy.

The approved boxes are already included. No annotation approval is applied by the setup script.

In the [prepared workspace](../../../docs/reproducibility.md), open `clip_vision_shap_500_coco/`. The original runners are `full_run/run_full_shap.py` and `full_run/run_metrics_phase7.py`.

[Browse the plots, tables and full downloads](results/)
