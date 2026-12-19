@echo off
rem Step 8: Kernel SHAP main runs, SST-2 then AG News, one at a time. Rerun this file to resume after a stop.
cd /d "%~dp0"
set PY=__RFEM_PYTHON__
echo SST-2 started %date% %time% (log: final_logs\step8_kshap_sst2.log)
"%PY%" -u 04_kernel_shap\kshap_eval.py sst2 >> final_logs\step8_kshap_sst2.log 2>&1
if errorlevel 1 (
  echo SST-2 stopped with an error or thermal stop. See final_logs\step8_kshap_sst2.log
  pause
  exit /b 1
)
echo AG News started %date% %time% (log: final_logs\step8_kshap_agnews.log)
"%PY%" -u 04_kernel_shap\kshap_eval.py agnews >> final_logs\step8_kshap_agnews.log 2>&1
if errorlevel 1 (
  echo AG News stopped with an error or thermal stop. See final_logs\step8_kshap_agnews.log
  pause
  exit /b 1
)
echo Step 8 finished %date% %time%
pause
