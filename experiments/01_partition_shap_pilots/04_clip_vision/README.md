# CLIP vision pilot

Each image is compared with perturbed versions of itself. The 224 by 224 crop gives a seven by seven grid of patches. The localization test uses [target boxes](annotations/pointing_game_boxes.csv) on that crop.

1. [Generate the explanations](shap/).
2. [Evaluate their rankings](faithfulness_metrics/).

The [image list](data/images.csv) records the exact input hashes. Images are supplied separately.

[Browse the plots, tables and full downloads](results/)
