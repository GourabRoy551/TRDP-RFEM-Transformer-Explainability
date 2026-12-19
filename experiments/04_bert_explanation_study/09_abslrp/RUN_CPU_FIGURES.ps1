$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
Set-Location -LiteralPath '..'
$rfemExe = '__RFEM_PYTHON__'
while (!(Test-Path -LiteralPath 'abslrp_bert/outputs/STEP6_STATUS.json')) {
    Start-Sleep -Seconds 10
}
& $rfemExe -B 'abslrp_bert/code/step8_main_figures.py' 1> 'abslrp_bert/logs/step8_main_figures.log' 2> 'abslrp_bert/logs/step8_main_figures.stderr.log'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $rfemExe -B 'abslrp_bert/code/step8_layer_figures.py' 1> 'abslrp_bert/logs/step8_layer_figures.log' 2> 'abslrp_bert/logs/step8_layer_figures.stderr.log'
exit $LASTEXITCODE
