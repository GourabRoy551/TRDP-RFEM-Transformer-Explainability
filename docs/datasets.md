# Data and model inputs

## TRDP I inputs

Both text encoders started with [the same ten hand-written sentences](../TRDP1_RFEM_Foundations/01_original_rfem/data/sentences.csv). Their IDs, text and labels match the first ten rows of the TRDP II pilots. The [image manifest](../TRDP1_RFEM_Foundations/01_original_rfem/data/image_manifest.csv) records the original JPEG hashes, the later JPEG hashes and the decoded RGB hashes. Every pair has identical RGB pixels but different file bytes. Keep the two image folders separate for the hash checks.

The two quantitative projects used the same stratified sample of 10,000 SST-2 training rows, seed 42. There are 4,422 negative and 5,578 positive examples. The [subset metadata](../TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/configs/subset_seed42.json) includes the source, sampled file and ordered row ID hashes. The sample can include sentence fragments. The full training data and image folders are supplied locally.

## TRDP II inputs

The same sentence can appear in more than one study. The 500-sentence benchmark is a subset of SST-2 development data. The later BERT study uses the full validation split, so we do not count these as independent datasets.

| Study | Input | What is in this repository |
|---|---|---|
| BERT margin | Ten hand-written examples | [S1 to S10](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/01_bert_margin/data/sentences.csv) |
| Dual-class pilots | The ten examples plus ten curated SST-2 reviews | [20 sentences](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/02_bert_dual_class/data/sentences_20_curated.csv) |
| CLIP design | Development split, separate stability set and final set | [Small subsets and manifests](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/01_clip_text_improvement/data/) |
| BERT and CLIP text | Balanced SST-2 sample | [500 frozen rows](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/data/evaluation_500.csv) |
| Vision pilot | Ten original JPEGs | [Image IDs and hashes](../TRDP2_Explanation_Evaluation/01_partition_shap_pilots/04_clip_vision/data/images.csv) |
| CLIP vision | COCO val2017 | [500 selected images](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/data/images.csv) and [reviewed boxes](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/03_clip_vision_coco_500/annotation_review/pointing_game_boxes.csv) |
| BERT sentiment | SST-2 validation, 872 examples | [Split metadata](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/05_rfem_sst2/data/) |
| BERT topic classification | AG News test sample, 250 examples per class | [Frozen sample](../TRDP2_Explanation_Evaluation/04_bert_explanation_study/06_rfem_agnews/data/main_test1000_seed42.csv) |

## Supplying the larger inputs

The paths below are relative to the prepared working directory.

- For the original text preparation, use `inputs/SST-2/train.tsv` and `inputs/SST-2/dev.tsv`, or supply their directory with `--sst2`. For the lexical rationale evaluation, also supply the original Stanford Sentiment Treebank files specified in the [metrics config](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/faithfulness_metrics/config.json). Run `clip_text_shap_improved/scripts/prepare_datasets.py` to recreate the large training and prompt-validation splits.
- The SST-2 and AG News notebooks use their own verified dataset loaders. Check the dataset and model revisions before running the cells that fetch missing files.
- Put the original ten JPEGs in `clip_vision_images/images/`. A matching name is insufficient. Verify the SHA-256 values against the pilot manifest.
- For COCO, use the validation images and instance annotations from [COCO 2017](https://cocodataset.org/#download). Use the preparation scripts or supply the selected JPEGs in `clip_vision_shap_500_coco/clip_vision_shap_500/data/images/`. The 5,000-row candidate manifest and 500-row evaluation list serve different purposes.

## Checkpoints

The text checkpoints are `textattack/bert-base-uncased-SST-2` and `textattack/bert-base-uncased-ag-news`. The two CLIP encoders come from `openai/clip-vit-base-patch32`. Most benchmark scripts load from the local Hugging Face cache. The [results release](results.md) includes the saved per-example arrays. Raw image collections, model weights and training caches are excluded.
