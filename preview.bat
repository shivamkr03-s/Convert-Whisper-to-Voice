@echo off
cd /d "%~dp0"
set "PY=%LocalAppData%\Python\pythoncore-3.15-64\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import numpy" || goto missing
start "SwarAI recorder" "%PY%" -m backend.preview
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:8765
exit /b
:missing
echo Install Python and NumPy, or open SwarAI-Preview.html for the converter alone.
pause
