@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\AppData\Local\Python\pythoncore-3.15-64\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined SWAR_DATA if not exist "%USERPROFILE%\.swarai\swar.db" set "SWAR_DATA=%LOCALAPPDATA%\SwarAI\data"
set "TARGET=%CD%\SwarAI-Preview.html"
echo Starting SwarAI. Keep the recorder window open while using the app.
"%PY%" -c "import numpy, backend.preview" 2>nul || goto open
"%PY%" -m scripts.launch_chrome
if not errorlevel 1 exit /b 0
:open
echo Opening the standalone DSP preview.
start "" chrome.exe "%TARGET%" 2>nul || start "" "%TARGET%"
