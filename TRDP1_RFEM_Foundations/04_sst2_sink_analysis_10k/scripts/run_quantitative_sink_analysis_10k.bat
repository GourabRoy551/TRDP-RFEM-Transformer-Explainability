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

call "%SCRIPT_DIR%run_quantitative_sink_analysis.bat" ^
    --split-file "%SUBSET_FILE%" ^
    --split-name train_10k ^
    --run-name sst2_train_10k_sink_validation ^
    %*
