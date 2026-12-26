@echo off
cd /d "%~dp0"
.venv\Scripts\python -m ml.train --mode baseline %*
pause
