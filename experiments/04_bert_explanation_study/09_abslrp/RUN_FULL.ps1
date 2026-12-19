$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
Set-Location -LiteralPath '..'
$rfemExe = '__RFEM_PYTHON__'
& $rfemExe -B 'abslrp_bert/code/step5_full.py' sst2 1> 'abslrp_bert/logs/step5_sst2.log' 2> 'abslrp_bert/logs/step5_sst2.stderr.log'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $rfemExe -B 'abslrp_bert/code/step5_full.py' agnews 1> 'abslrp_bert/logs/step5_agnews.log' 2> 'abslrp_bert/logs/step5_agnews.stderr.log'
exit $LASTEXITCODE
