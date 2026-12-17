@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "import joblib, pandas, sklearn, matplotlib" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" src\web.py
if not errorlevel 1 exit /b 0
:failed
echo Could not start the UI. Check the error above and confirm Python 3.12 is installed.
pause
exit /b 1
