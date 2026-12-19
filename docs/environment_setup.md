# Environment

We ran the later experiments on Windows with Python 3.11 in a Conda environment called `rfem`. The [recorded environment](../TRDP2_Explanation_Evaluation/03_shap_vs_rfem_500/ENVIRONMENT.json) gives the PyTorch build, model checks and library versions for the paired benchmark. The pilots were developed separately, so we kept the original requirement files with their experiments.

## Reading the results

`python tools/compare_bert.py` and `python tools/prepare_workspace.py` use the Python standard library. The second command sets the interpreter in the staged scripts to the one running the command. Activate the desired environment first.

## TRDP I

The [sink analysis](../TRDP1_RFEM_Foundations/04_sst2_sink_analysis_10k/requirements.txt) and [variants analysis](../TRDP1_RFEM_Foundations/05_bert_variants_faithfulness_10k/requirements.txt) use PyTorch, Transformers, NumPy and Matplotlib. The vision pilots also import Pillow. For the notebook use a Jupyter kernel in that environment. The original Windows launchers expect a virtual environment under `sst2_quantitative_analysis/.venv`. The Python commands in the [run guide](reproducibility.md#trdp-i) use your active interpreter instead.

The original pilots load checkpoints and create figure directories when imported. Run them in a prepared working copy. A compatible Transformers implementation must return attention tensors. The quantitative scripts explicitly request eager attention where supported.

## Running the experiments

For the 500-sentence Partition SHAP benchmark, use the [recorded requirements](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/02_bert_vs_clip_text_sst2_500/shap/requirements.txt). For the CLIP design study, see [its requirements](../TRDP2_Explanation_Evaluation/02_partition_shap_benchmarks/01_clip_text_improvement/requirements.txt). Install the matching PyTorch build for your hardware. The original model runs used CUDA. You can run the numerical RFEM fixture tests on CPU.

For the later BERT notebooks and analysis, use the `rfem` environment name. The notebooks check it. In addition to PyTorch and Transformers, the analysis uses NumPy, pandas, PyArrow, SciPy, scikit-learn, Matplotlib, Pillow, tqdm, Hugging Face Hub, safetensors and a Jupyter kernel. The optional absLRP reference check also uses torchvision, timm, einops and pydantic. The [reference project](https://github.com/davor10105/relative-absolute-magnitude-propagation/tree/130e4e14cdae2da07dae7da5941f09988294d775) is separate from the BERT implementation.

## Working copies

Run the setup command from the repository root. Paths such as `__WORK__`, `__SST2__`, `__TRDP1__` and `__RFEM_PYTHON__` in the archived scripts and settings are filled in **only in the working copy**. The [layout mapping](../tools/layout.json) records each original destination and the repository file that supplies it. That is why several paths in the prepared workspace differ from the numbered folders on GitHub.

Use a short checkout path on Windows. Some original output filenames contain both the experiment and the run ID. The PowerShell and batch launchers, temperature monitors and CUDA guards are specific to the original Windows setup. Check their hardware requirements before starting a long run. A complete run also needs the [external inputs](datasets.md).
