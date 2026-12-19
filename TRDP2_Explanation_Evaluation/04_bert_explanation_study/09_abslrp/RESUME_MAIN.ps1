$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
Set-Location -LiteralPath '..'
& '__RFEM_PYTHON__' -B 'abslrp_bert/code/step5_full.py' agnews 1> 'abslrp_bert/logs/step5_agnews_resume1.log' 2> 'abslrp_bert/logs/step5_agnews_resume1.stderr.log'
exit $LASTEXITCODE
