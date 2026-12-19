param(
    [string]$Python = "__RFEM_PYTHON__",
    [string]$SentenceIds = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$arguments = @((Join-Path $root "src\run_controlled_ablation.py"))
if ($SentenceIds) { $arguments += @("--sentence-ids", $SentenceIds) }
if ($OutputDir) { $arguments += @("--output-dir", $OutputDir) }
& $Python @arguments
exit $LASTEXITCODE
