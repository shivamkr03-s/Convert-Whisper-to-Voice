@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" (
 "%PY%" -c "import torch,torchaudio,transformers,speechbrain,librosa,fastapi,faster_whisper" 2>nul && goto launch
)
set "PY=.venv-research\Scripts\python.exe"
if not exist "%PY%" goto missing
:launch
if not exist frontend\dist\index.html goto missing
for %%M in (asr tts hifigan wavlm ecapa) do if not exist models\%%M\.ready goto missing
echo Synthetic pilot only. Your actual output quality may be poor. Real methods remain gated.
start "SwarAI research API" "%PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
timeout /t 5 /nobreak >nul
start "" http://127.0.0.1:8000
exit /b 0
:missing
echo Run Setup-Research-Pilot.bat first. Existing GPU environment is not overwritten.
pause
exit /b 1
