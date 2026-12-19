@echo off
setlocal
rem One double-click: check the rfem environment (no installs), run the tests, run all
rem 500 images as run coco500_val2017 (add --resume to continue an interrupted run).
rem Everything is logged to ..\logs\.
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "RUN_NAME=coco500_val2017"
set "LOG_DIR=%SCRIPT_DIR%..\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG=%LOG_DIR%\shap_%RUN_NAME%.log"

call "%SCRIPT_DIR%find_python.bat"
if not defined PYTHON_EXE (
    echo Could not find the conda environment rfem. > "%LOG%"
    type "%LOG%"
    pause
    exit /b 1
)
echo [1/3] Environment: %PYTHON_EXE%
echo PYTHON_EXE=%PYTHON_EXE% > "%LOG%"
"%PYTHON_EXE%" -c "import importlib.util as u, sys; missing=[m for m in ('shap','torch','transformers','scipy','matplotlib','PIL') if u.find_spec(m) is None]; print('missing:', ' '.join(missing) or 'none'); sys.exit(1 if missing else 0)" >> "%LOG%" 2>&1
if errorlevel 1 (
    echo Missing packages in rfem - see %LOG%. Nothing is installed automatically.
    pause
    exit /b 1
)
"%PYTHON_EXE%" -c "import platform, shap, torch, transformers, numpy, scipy, matplotlib; print('versions: python', platform.python_version(), '| shap', shap.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__)" >> "%LOG%" 2>&1

echo [2/3] Running tests ...
echo. >> "%LOG%"
echo ===== TESTS ===== >> "%LOG%"
"%PYTHON_EXE%" -m pytest tests -p no:cacheprovider -v >> "%LOG%" 2>&1
if errorlevel 1 (
    echo TESTS FAILED - see %LOG%
    pause
    exit /b 1
)

echo [3/3] Running CLIP Vision SHAP on 500 images ...
echo. >> "%LOG%"
echo ===== EXPERIMENT ===== >> "%LOG%"
"%PYTHON_EXE%" "%SCRIPT_DIR%src\run_shap.py" --run-name %RUN_NAME% %* >> "%LOG%" 2>&1
if errorlevel 1 (
    echo FAILED or a gate failed - see %LOG%
) else (
    echo DONE - results in outputs\values, outputs\plots, outputs\evaluation\%RUN_NAME%
)
echo Log: %LOG%
pause
