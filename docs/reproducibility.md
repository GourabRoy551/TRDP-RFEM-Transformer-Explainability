# Reproducing the experiments

## 1. Check the saved numbers

From the repository root, run `python tools/compare_bert.py`. It checks that insertion AUC minus deletion AUC agrees with the stored gap, that the eligible and excluded counts add up, and that the seven baseline rows agree across the two rounds. It then prints the ten methods. No inference is performed.

## 2. Prepare a workspace

Activate the [experiment environment](environment_setup.md) and run this from the checkout.

```bash
python tools/prepare_workspace.py --name local
```

This creates `.runs/local/` and refuses to replace an existing run. Use a new name after changing the source. It restores the relative paths used by the experiment scripts and puts the shared reference files where the original loaders expect them. Checked-in summary tables stay outside the run directory so they cannot be mistaken for new results.

Optional inputs are directories on your machine. Supply them when creating the run, as shown below.

```bash
python tools/prepare_workspace.py --name full --sst2 "path/to/SST-2" --trdp1 "path/to/TRDP1/trdp" --coco-images "path/to/val2017" --pilot-images "path/to/pilot/images"
```

The two image options copy only the listed files and verify their hashes. The TRDP I directory is needed for checks against the separate original sources. The snapshot tests work from the bundled fixtures. See [datasets](datasets.md) for the other inputs.

## 3. Run selected checks

From the prepared directory, run the following in a shell with the experiment environment active.

```bash
cd rfem_500_experiments
python -B -m pytest -q shared/tests/test_core_units.py shared/tests/test_trdp1_regression.py
cd ../bert_clip_shap_faithfulness_metrics
python -B -m pytest -q tests/test_metrics_core.py
cd ../clip_vision_shap_faithfulness_metrics
python -B -m pytest -q tests/test_vision_metrics.py
```

The RFEM suite includes a bit-for-bit CPU comparison. Different thread settings can change the last bits of intermediate vision rollouts. The per-stage tests also check numerical tolerances. The full test directories contain additional checks that require original files, images, model weights, checkpoints or completed runs. Run each project's tests separately because several projects use the same local module names.

## 4. Run order

The paths below are relative to the prepared directory. Use the actual scripts inside that directory, especially for notebooks and cross-project evaluations.

### Partition SHAP

1. Start with `bert_shap/run_qualitative_shap.bat`. The next two launchers are `bert_shap/dual_class_bert/run_dual_class_shap.bat` and `clip_text_shap/run_clip_text_shap.bat`. The CLIP comparison reads the dual-class BERT results.
2. In `clip_text_shap_improved`, run `python scripts/prepare_datasets.py` with the SST-2 inputs. Run the four launchers in order, starting with `run_parts_1_2.bat`, then `run_parts_3_4.bat`, `run_part5.bat` and `run_parts_6_7.bat`. The frozen prompt and evaluation files are included for the separate 500-sentence benchmark.
3. In `bert_clip_partition_shap_500`, start with `python src/run_experiment.py --stage prepare`. This checks the 500 rows without running either model. Subsequent stages are `score`, `smoke`, `shap`, `metrics`, `plots` and `wordbars`. Run `bert_clip_shap_faithfulness_metrics/src/run_metrics.py` after the text explanations exist.
4. For the ten images, use `clip_vision_shap/src/run_shap.py` followed by `clip_vision_shap_faithfulness_metrics/src/run_vision_metrics.py`. For COCO, verify the input hashes and boxes before using `clip_vision_shap_500_coco/full_run/run_full_shap.py` and `run_metrics_phase7.py`. The smoke runner is in `smoke/run_smoke_test.py`.

### Paired SHAP and RFEM benchmark

The [specification](../experiments/03_shap_vs_rfem_500/SPEC_LOCK.md) records the filtering and readout used for each encoder. In `rfem_500_experiments`, each of `bert_rfem_500`, `clip_text_rfem_500` and `clip_vision_rfem_500` contains its own generator, evaluator and checks.

Run the following inside one of the two text folders to generate a smoke sample. For vision, omit `--set evaluation` and use `--out outputs/values/smoke`.

```bash
python src/generate.py --set evaluation --ids-file config/smoke_set.json --out outputs/values/smoke/evaluation
```

For the full set, omit `--ids-file config/smoke_set.json` and use `--out outputs/values/full`. Follow generation with `python src/evaluate_metrics.py`. The full comparison in `comparison/src/build_comparison.py` needs the stored outputs and audits from all three models. Historical integrity checks against every file in the original run require the original workspace artifacts. The compact CSV tables alone cannot satisfy them.

### BERT study

Work under `RFEM_BERT_explanation_study`. The initial comparison and three ablations have individual PowerShell launchers. Their source loaders preserve the supplied RFEM functions.

1. Run the two method notebooks and the comparison notebook under `bert_rfem_from_zero`, then the two method notebooks under `bert_rfem_agnews`. Use the prepared notebooks. Setup assigns stable local run IDs for the downstream readers. A fresh workspace keeps reruns separate.
2. The two-dataset analysis lives under `bert_rfem_agnews/03_bert_embedding` in the working copy. Follow A through E, including the pilot checks before the full norm-weighted evaluation. For long GPU jobs, use the accompanying watchdog and run one job at a time.
3. In `bert_rfem_agnews/04_kernel_shap`, run the estimator checks and pilot before the full evaluation. The original full launcher is `bert_rfem_agnews/RUN_STEP8_KSHAP.bat`. The seven-method comparison reads the earlier saved runs.
4. The absLRP extension uses `abslrp_bert/code/`. The optional reference check expects the [pinned source](https://github.com/davor10105/relative-absolute-magnitude-propagation/tree/130e4e14cdae2da07dae7da5941f09988294d775) under `abslrp_bert/third_party/relative-absolute-magnitude-propagation/`. Follow the numbered scripts for the implementation checks, worked examples, pilot, full evaluation, combined table and mosaics. The combined table depends on the earlier per-sentence baseline records. The independent [table reader](../tools/compare_bert.py) only needs the published CSV files.

The generated run folders are ignored by Git. Some original runners also write local diagnostic summaries and figures. The [results index](results.md) links to the saved plots, per-example data and intermediate results. The downloadable files are kept separate from newly generated runs.
