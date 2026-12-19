@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "SUBSET_FILE=%SCRIPT_DIR%data\SST-2\sst2_train_10k_seed42.tsv"

if not exist "%SUBSET_FILE%" (
    echo 10k SST-2 subset was not found at:
    echo   %SUBSET_FILE%
    echo.
    echo Create it first with:
    echo   "%SCRIPT_DIR%.venv\Scripts\python.exe" "%SCRIPT_DIR%make_10k_sst2_subset.py"
    exit /b 1
)

rem Run the full 10k sink analysis WITH AOPC faithfulness metrics.
rem AOPC is computed on the first 1000 examples by default (~8 min extra).
rem Pass --aopc-max-examples 500 to halve that, or 0 for all 10k (very slow).
rem
rem Outputs written to:
rem   outputs\sst2_train_10k_aopc_validation\
rem     aopc_metrics.csv
rem     aopc_summary.csv
rem     figures\aopc_by_method.pdf
rem     figures\aopc_value_matrix.pdf
rem     ... (all standard outputs also present)

call "%SCRIPT_DIR%run_quantitative_sink_analysis.bat" ^
    --split-file "%SUBSET_FILE%" ^
    --split-name train_10k ^
    --run-name sst2_train_10k_aopc_validation ^
    --aopc ^
    --aopc-k-fractions 0.10 0.20 0.30 0.50 ^
    --aopc-max-examples 1000 ^
    %*
