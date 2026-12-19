$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
Set-Location -LiteralPath '..'
$rfemExe = '__RFEM_PYTHON__'
foreach ($dataset in @('sst2','agnews')) {
    $state = Get-Content ('abslrp_bert/outputs/'+$dataset+'/STATUS.json') -Raw | ConvertFrom-Json
    if (!$state.complete) { Write-Output "Stopped: full run $dataset incomplete"; exit 1 }
}
& $rfemExe -B 'abslrp_bert/code/step6_combined.py' 1> 'abslrp_bert/logs/step6_combined.log' 2> 'abslrp_bert/logs/step6_combined.stderr.log'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $rfemExe -B 'abslrp_bert/code/step7_mosaic_run.py' sst2 1> 'abslrp_bert/logs/step7_mosaics_sst2.log' 2> 'abslrp_bert/logs/step7_mosaics_sst2.stderr.log'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $rfemExe -B 'abslrp_bert/code/step7_mosaic_run.py' agnews 1> 'abslrp_bert/logs/step7_mosaics_agnews.log' 2> 'abslrp_bert/logs/step7_mosaics_agnews.stderr.log'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $rfemExe -B 'abslrp_bert/code/step7_focus_summary.py' 1> 'abslrp_bert/logs/step7_focus_summary.log' 2> 'abslrp_bert/logs/step7_focus_summary.stderr.log'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $rfemExe -B 'abslrp_bert/code/step8_focus_figures.py' 1> 'abslrp_bert/logs/step8_focus_figures.log' 2> 'abslrp_bert/logs/step8_focus_figures.stderr.log'
exit $LASTEXITCODE
