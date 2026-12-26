@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || goto failed
.venv\Scripts\python -m pip install -U pip || goto failed
.venv\Scripts\python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu || goto failed
.venv\Scripts\python -m pip install -r backend\requirements.txt || goto failed
.venv\Scripts\python -m pip check || goto failed
pushd frontend
call npm.cmd install || goto failed
call npm.cmd run build || goto failed
popd
echo Ready. Use start_project.bat
pause
exit /b 0
:failed
echo Setup failed. See README.md. The HTML preview also works offline.
pause
exit /b 1
