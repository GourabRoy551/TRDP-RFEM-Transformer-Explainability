param(
    [string]$Python = "__RFEM_PYTHON__",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$arguments = @((Join-Path $root "src\run_experiment.py"))
if ($OutputDir) { $arguments += @("--output-dir", $OutputDir) }
& $Python @arguments
exit $LASTEXITCODE
