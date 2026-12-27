@echo off
setlocal
cd /d "%~dp0"
echo SwarAI local synthetic research pilot. This is NOT a real-whisper validated model.
echo Setup downloads public component models and dependencies once. No recording is uploaded.
if not exist frontend\dist\index.html (
 pushd frontend
 call npm.cmd install || (popd & goto failed)
 call npm.cmd run build:research || (popd & goto failed)
 popd
)
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" (
 "%PY%" -c "import torch,torchaudio,transformers,speechbrain,librosa,fastapi,faster_whisper" 2>nul && goto components
)
set "PY=.venv-research\Scripts\python.exe"
if not exist "%PY%" (
 py -3.11 -m venv .venv-research || goto failed
)
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchaudio==2.6.0 || goto failed
"%PY%" -m pip install -r backend\requirements.txt || goto failed
"%PY%" -m pip check || goto failed
:components
set HF_HUB_DOWNLOAD_TIMEOUT=180
set HF_HUB_ETAG_TIMEOUT=60
set HF_HUB_DISABLE_XET=1
"%PY%" -m scripts.download --pinned asr tts tts_en hifigan wavlm ecapa || goto failed
"%PY%" -c "import torch; print('Compute:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || goto failed
if exist research_checkpoints\manifest.json (
 "%PY%" -m scripts.install_published_pilots || goto failed
)
echo Setup finished. Run Start-Research-Pilot.bat.
pause
exit /b 0
:missing
echo The prebuilt local research UI is missing. Restore the full research bundle.
goto failed
:failed
echo Setup did not complete. Check the error above and retry; this does not mean the models are working.
pause
exit /b 1
