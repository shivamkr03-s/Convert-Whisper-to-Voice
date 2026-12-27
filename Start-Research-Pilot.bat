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
powershell -NoProfile -Command "try { if ((Invoke-RestMethod http://127.0.0.1:8000/api/health -TimeoutSec 2).ok) { exit 0 }; exit 1 } catch { exit 1 }" >nul 2>nul
if not errorlevel 1 goto open
start "SwarAI research API" "%PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { if ((Invoke-RestMethod http://127.0.0.1:8000/api/health -TimeoutSec 2).ok) { exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"
if errorlevel 1 (
 echo Local server did not start. Check the server window, setup or port 8000.
 pause
 exit /b 1
)
:open
start "" "http://127.0.0.1:8000/?method=conformer_residual_exp"
exit /b 0
:missing
echo Run Setup-Research-Pilot.bat first. Existing GPU environment is not overwritten.
pause
exit /b 1
