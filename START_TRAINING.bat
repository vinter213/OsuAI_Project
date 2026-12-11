@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto error
)
if not exist ".venv\installed.flag" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
    echo installed>".venv\installed.flag"
)
".venv\Scripts\python.exe" fly_big_black.py --vision-fps 60 --memory-ms 0 --jump-boost 5.0 --cv-threads 2 --no-modulation
if errorlevel 1 goto error
exit /b 0
:error
echo Check the messages above. Python 3.12 x64 and local tosu are required.
pause
exit /b 1
