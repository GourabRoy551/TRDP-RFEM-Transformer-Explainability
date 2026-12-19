@echo off
title RFEM final watchdog - keep this window open
cd /d "%~dp0"
"__RFEM_PYTHON__" final_tools\final_watchdog.py
echo.
echo Watchdog stopped. Press any key to close.
pause >nul
