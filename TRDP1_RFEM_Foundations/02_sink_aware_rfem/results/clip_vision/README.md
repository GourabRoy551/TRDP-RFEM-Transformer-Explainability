# Sink-aware RFEM on CLIP vision

[Experiment](../../) · [All results](../../../../docs/results.md) · [Download 680 original figures](https://github.com/GourabRoy551/TRDP-RFEM-Transformer-Explainability/releases/download/trdp1-results-v1/02-sink-aware-clip-vision.zip)

The panels follow the 49 patch scores from the CLS row. The original overlays resize the full image for display. The model sees a centered crop, so use the later crop-aligned benchmark for localization measurements.

![Sink-aware RFEM on Image I1 at four K values](plots/I1_k_sweep.png)

### Image I1 in detail

[Last-layer attention](plots/I1_last_layer.png) · [Rollout](plots/I1_rollout.png) · [Filtered head](plots/I1_filtered_head.png) · [Sparsity](plots/I1_sparsity.png) · [Patch scores](plots/I1_patch_scores.png)

The filter diagnostics use K = 0.5. The sweep shows K = 0, 0.3, 0.5 and 1.0.

### All ten images

[I1](plots/I1_k_sweep.png) · [I2](plots/I2_k_sweep.png) · [I3](plots/I3_k_sweep.png) · [I4](plots/I4_k_sweep.png) · [I5](plots/I5_k_sweep.png) · [I6](plots/I6_k_sweep.png) · [I7](plots/I7_k_sweep.png) · [I8](plots/I8_k_sweep.png) · [I9](plots/I9_k_sweep.png) · [I10](plots/I10_k_sweep.png)

[Input file identifiers and checksums](../../../01_original_rfem/data/image_manifest.csv)
