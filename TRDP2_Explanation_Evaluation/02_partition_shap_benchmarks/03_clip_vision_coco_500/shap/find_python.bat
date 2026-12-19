@echo off
rem Sets PYTHON_EXE to the python.exe of the existing conda environment rfem.
rem Override by setting CLIP_VISION_SHAP_500_PYTHON before calling. Never installs anything.
set "PYTHON_EXE="
if defined CLIP_VISION_SHAP_500_PYTHON (
    set "PYTHON_EXE=%CLIP_VISION_SHAP_500_PYTHON%"
    goto :eof
)
if exist "%USERPROFILE%\miniconda3\envs\RFEM\python.exe" set "PYTHON_EXE=%USERPROFILE%\miniconda3\envs\RFEM\python.exe"
if defined PYTHON_EXE goto :eof
for %%R in ("%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
    if not defined PYTHON_EXE if exist "%%~R\envs\rfem\python.exe" set "PYTHON_EXE=%%~R\envs\rfem\python.exe"
)
goto :eof
