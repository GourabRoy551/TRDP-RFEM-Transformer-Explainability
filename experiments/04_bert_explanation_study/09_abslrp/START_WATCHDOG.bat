@echo off
title absLRP-BERT watchdog - keep this window open
cd /d "%~dp0"
"__RFEM_PYTHON__" tools\abslrp_watchdog.py
echo.
echo Watchdog stopped. Press any key to close.
pause >nul
