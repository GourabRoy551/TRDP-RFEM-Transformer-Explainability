# COCO explanation evaluation

The saved box coordinates are in the CLIP crop coordinate system. The evaluator computes both strict pointing accuracy and pointing with a 15-pixel tolerance, along with deletion and insertion curves.

In the [prepared workspace](../../../../docs/reproducibility.md), open `clip_vision_shap_500_coco/clip_vision_shap_500_metrics/`. Use `python src/run_vision_metrics.py --help` for the evaluator options.
