$ErrorActionPreference = "Stop"
$python = "__RFEM_PYTHON__"
$script = Join-Path $PSScriptRoot "src\run_dual_comparison_k_sweep.py"
& $python $script
if ($LASTEXITCODE -ne 0) {
    throw "Dual RFEM K-sweep failed with exit code $LASTEXITCODE"
}
