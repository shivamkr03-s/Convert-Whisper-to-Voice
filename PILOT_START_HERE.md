# START HERE: SwarAI synthetic research pilot

This bundle is a **local, experimentally trained research prototype**. It includes the React research UI, FastAPI source, three actual synthetic direct-conversion checkpoints and seven held-out method reports. It does not include private voice recordings or heavy public pretrained component weights. The matching dataset is a separate ZIP; you only need it for training/evaluation reproduction, not conversion.

## Run on Windows

1. Extract to a fresh folder, e.g. `C:\SwarAI-Pilot`. Do not overwrite an existing project or GPU setup. Install CPython 3.11 if needed.
2. Run `Setup-Research-Pilot.bat`. It reuses an existing compatible `.venv` in this folder or creates a separate CPU `.venv-research`. It downloads the exact public component model versions recorded in `docs/public-model-revisions.json` (internet needed once, roughly a gigabyte of model files plus Python packages).
3. Run `Start-Research-Pilot.bat`. Opens `http://127.0.0.1:8000`. Upload or record a short clip. Choose a **synthetic pilot** method or Hindi ASR–TTS. No recording is uploaded to a third-party server. Real direct-conversion methods remain unavailable until trained and evaluated using genuine paired recordings.
4. Read `docs/PilotResults.html` and `docs/SyntheticPilot.md`. The observed pilot direct-model output is not reliable natural speech. The report shows actual measured errors, not invented accuracy.

The application was tested on a CPU cloud computer using its actual FastAPI conversion endpoints. Windows-specific launchers were prepared but could not be executed on the disconnected laptop; local GPU setup is not verified.

## Reproduce or continue training

Extract the separately supplied `SwarAI-Hindi-Synthetic-Pairs.zip` into a private folder. The dataset root is `pseudo-hindi` with `metadata.csv`. Use the commands in `docs/SyntheticPilot.md`. Preserve the dataset and speaker split. The companion full training-checkpoint archive contains optimizer state/last.pt for exact-run continuation. This demo bundle contains only best.pt for inference. Never overwrite real-model weights or commit the checkpoint/audio files to GitHub.

Existing hosted demo: https://convert-whisper-to-voice.vercel.app (browser ASR/TTS and DSP). The static host cannot run the local PyTorch direct models. GitHub: https://github.com/shivamkr03-s/Convert-Whisper-to-Voice. The new local research source and results are packaged here; pushing pending changes requires the authorized signed-in computer. No public model weights or private recordings have been pushed.
