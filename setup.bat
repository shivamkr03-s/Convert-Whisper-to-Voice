@echo off
setlocal
cd /d "%~dp0"
set "PY311=%LOCALAPPDATA%\Python\pythoncore-3.11-64\python.exe"
if not exist ".venv\Scripts\python.exe" (
 if exist "%PY311%" (
  "%PY311%" -m venv .venv || goto failed
 ) else (
  py -3.11 -m venv .venv || goto failed
 )
)
set "INDEX=https://download.pytorch.org/whl/cu124"
if /I "%~1"=="--cpu" set "INDEX=https://download.pytorch.org/whl/cpu"
.venv\Scripts\python -m pip install -U pip || goto failed
.venv\Scripts\python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url "%INDEX%" || goto failed
.venv\Scripts\python -m pip install -r backend\requirements.txt || goto failed
.venv\Scripts\python -m pip check || goto failed
if /I not "%~1"=="--cpu" (
 .venv\Scripts\python -c "import torch; print(torch.__version__,torch.cuda.get_device_name(0)); assert torch.cuda.is_available()" || goto failed
)
pushd frontend
call npm.cmd install || goto failed
call npm.cmd run build || goto failed
popd
echo Ready. Use start_project.bat. Use setup.bat --cpu for an explicit CPU-only installation.
pause
exit /b 0
:failed
echo Setup failed. See README.md. Do not report GPU training ready until CUDA check passes.
pause
exit /b 1
