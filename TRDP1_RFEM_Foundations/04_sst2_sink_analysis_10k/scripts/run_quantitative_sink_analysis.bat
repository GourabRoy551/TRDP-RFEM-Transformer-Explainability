@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
set "REQ_FILE=%SCRIPT_DIR%requirements.txt"

if not exist "%PYTHON_EXE%" (
    where uv >nul 2>nul
    if errorlevel 1 (
        echo Local Python was not found at:
        echo   %PYTHON_EXE%
        echo.
        echo uv was also not found on PATH, so the environment cannot be created automatically.
        echo Install Python or uv, then run this file again.
        exit /b 1
    )

    echo Creating local Python environment in sst2_quantitative_analysis\.venv ...
    uv venv "%SCRIPT_DIR%.venv" --python 3.12
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" -c "import torch, transformers, matplotlib, numpy" >nul 2>nul
if errorlevel 1 (
    where uv >nul 2>nul
    if errorlevel 1 (
        echo Required packages are missing and uv is not available to install them.
        echo Install the packages listed in:
        echo   %REQ_FILE%
        exit /b 1
    )

    echo Installing quantitative-analysis requirements ...
    uv pip install --python "%PYTHON_EXE%" -r "%REQ_FILE%"
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" "%SCRIPT_DIR%quantitative_sink_analysis.py" %*
