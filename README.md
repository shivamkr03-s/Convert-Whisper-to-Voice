# SwarAI
## Hindi Whisper-to-Normal Speech Conversion Using Deep Learning

From Whispers to Words · academic research prototype

[Transcript review, voice tone, WAV speed and trained method guide](docs/VoiceControls.md)

**Expanded synthetic dataset:** [400-pair Conformer evaluation](docs/ExpandedHindiSyntheticPilot.md). Acoustic measures improved, but word error regressed; existing checkpoint retained.

**Hindi recognition improvements:** [Browser compact model](docs/CompactHindiConditioning.md) and [validation-selected local GPU decoder](docs/HindiDecoderSelection.md). These are synthetic-data diagnostics, not real Hindi whisper validation.

**Phone-first web app:** [Browser quality and latency update](docs/PhoneFirstBrowserUpdate.md). Two on-device modes, installable offline app shell, no laptop required for browser conversion.

**Private mobile GPU companion:** [Setup and verified phone-size test](docs/MobileGPUCompanion.md). Optional private TLS connection to your laptop; no public GPU endpoint.

**Independent real-recording tone check:** [External English whisper benchmark](docs/ExternalRealWhisperBenchmark.md). The small genuine-English test did not establish speaker preservation; real Hindi paired data remain unavailable.

**Latest GPU residual pilot:** [public hash-verified checkpoints](research_checkpoints/README.md), [benchmark comparison](docs/ResearchResults.html), [real-data validation plan](docs/RealDataProtocol.md). These are synthetic-only local research methods; Vercel has no GPU inference service.

**Synthetic research pilot:** see [protocol and limitations](docs/SyntheticPilot.md). For a separately supplied evaluated pilot bundle, open `PILOT_START_HERE.md`. Synthetic methods are local-only and must not be presented as real-whisper validated models.

**Start here.** Extract the ZIP to a short path such as C:\SwarAI. The folder includes 500 Hindi prompts, a synthetic test signal and no voice recordings or trained conversion weights. No account is required.

| What you want | Start | Requirements |
|---|---|---|
| Listen to the DSP experiment | Open SwarAI-Preview.html in a desktop browser | No server. Try sample_audio/synthetic-noise.wav first. A microphone may require localhost. |
| Record pairs and inspect audio | Double-click preview.bat | Python with NumPy. The prebuilt React interface uses the lightweight local server on http://127.0.0.1:8765 |
| Full application | Run setup.bat and then start_project.bat | Internet for packages, CPython 3.11, Node 22.12+ or 24, FFmpeg. FastAPI serves the built UI on http://127.0.0.1:8000 |
| Hindi speech regeneration | Install asr and tts below, then reload | Separate AI voice. Recognition errors can change the words. |
| Direct conversion | Collect, train, evaluate and load the checkpoints below | No automatic substitution. No naturalness or identity guarantee. |

The portable file uses a browser resonator bank. The Python DSP experiment filters a pulse train through a smoothed spectral envelope. Both are synthetic voicing experiments. They can sound buzzy. The two versions are different algorithms. Do not report either as deep learning. The full UI uses WaveSurfer.js and Recharts. The lightweight build uses canvas, native media controls and SVG.

## Windows and VS Code

Install x64 Python 3.11 from https://www.python.org/downloads/windows/ with the launcher, Node from https://nodejs.org/ and FFmpeg from a Windows build linked by https://ffmpeg.org/download.html. Add its bin directory to PATH. Open the extracted folder in VS Code and select .venv\Scripts\python.exe after setup. Run in PowerShell from the folder containing this README.

~~~powershell
py -3.11 --version
node -v
npm.cmd -v
ffmpeg -version
.\setup.bat
.\.venv\Scripts\python.exe -m pytest -q
.\start_project.bat
~~~

The CPU setup creates a virtual environment, installs the paired Torch packages, checks Python dependencies and runs npm.cmd install and npm.cmd run build. No PowerShell policy changes are needed. For source development run start_backend.bat and start_frontend.bat in separate terminals. Vite forwards /api from port 5173. To run just the lightweight recorder on another system, install NumPy with python -m pip install numpy and run python -m backend.preview. Reload once startup finishes.

### GPU option

Check nvidia-smi and match the driver to the selected wheel with https://pytorch.org/get-started/previous-versions/. For a driver supporting the CUDA 12.4 build, replace both packages together. CPU inference remains available. Always check that CUDA is visible in the Python process being used.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --force-reinstall --no-deps torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $py -c "import torch,torchaudio;print(torch.__version__,torchaudio.__version__,torch.cuda.is_available());print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')"
~~~

The 6 GB laptop preset uses one item per batch, eight accumulation steps and 384-frame training crops. Full alignment and validation still use full utterances. Prefer 3–6 second takes. Set $env:SWAR_DEVICE="cpu" before starting the server or trainer to force CPU. Use a single inference worker. Restart after changing model files. The local ASR component uses CPU int8. The reviewed Hindi/English TTS and all installed residual mapper/vocoder paths use the selected GPU when available. On the hosted site choose a GPU method to open its local workspace; re-upload the clip locally.

### Install public models

Review docs/Research.md first. Scripts download repositories from Hugging Face into models/ and record the fetched commit in .ready. Use only trusted model repositories. Keep the same revisions for comparison. Model downloads require a network connection. No private audio is sent.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.download asr tts
& $py -m scripts.download hifigan
# Optional for the proposed model
& $py -m scripts.download wavlm ecapa
~~~

Reload to see available methods. For regeneration, choose Hindi ASR + TTS and check the transcript against what you said. The MMS voice has noncommercial licensing. For a direct CLI run use the following after training.

~~~powershell
& $py -m ml.predict whisper.wav output.wav --mode baseline
~~~

### Collect and train

1. Use Dataset studio in the server version. Explain local retention and training to the speaker. Register once per person. Record the prompt in a normal voice and then in a whisper. Check both takes by ear before saving. A person must keep the same ID across sessions. The browser remembers IDs locally. Record the anonymous ID separately for withdrawal.
2. Begin with the 50 pilot prompts. For example, try 10 sentences from each of three consenting adults before scaling toward 20–50 speakers. The first three speakers only establish the pipeline. Avoid private names and contact details. Keep the mic distance and room constant for the two takes.
3. Export ZIP, extract its contents to an empty private folder such as C:\SwarData\run1. The folder must directly contain metadata.csv and raw. Save the original export for reproducibility. A fresh export can reassign splits. Never combine exports after partitioning. Local recordings default to the current user's .swarai directory outside the repository. Do not place sensitive data in a cloud-synced project.
4. Run the commands below. For fewer than three speakers use --pilot --epochs 2 only. Pilot results stay in results/baseline-pilot. Never evaluate on training speakers. Test only after choosing hyperparameters using validation.
5. For Google Colab open ml/notebooks/SwarAI.ipynb in a GPU runtime. Only upload data after obtaining separate permission for cloud processing. Download experiment.zip and restore models and results under this folder. Keep the same input ZIP and .ready revisions.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$data = "C:\SwarData\run1"
& $py -m ml.train --mode baseline --data $data
& $py -m ml.evaluate --mode baseline --data $data --speaker --asr
& $py -m tensorboard.main --logdir results
~~~

Repeat with conformer and proposed. To resume an interrupted run append --resume and use the same export and config. Preserve the results directory and best checkpoint together. Save prior runs separately before changing ml/config.json. Evaluation also accepts whisper, gain, dsp and regen. The ASR and speaker metrics are optional. Do not publish transcript scores without a human check of the reference words. Dataset accuracy, MOS, PESQ and STOI are unavailable.

### Troubleshooting and deployment

* If py -3.11 fails, install that version alongside newer Python versions. If the server cannot start, open a terminal and run the module directly to see the traceback. Check the port and local firewall rules. Keep the browser and server on the same computer.
* A missing model means the selected repository or checkpoint is absent. An installed indicator checks files, not quality. Inspect the console for load errors and run pip check. If an input fails, try a 16 kHz mono PCM16 WAV. Encoded formats require browser support or FFmpeg. A playback speed menu is available on each comparison player.
* For Docker Desktop with Linux containers run docker compose up --build. Install model files on the host first or use docker compose run --rm swarai python -m scripts.download asr tts. Open http://127.0.0.1:8000. The CPU container uses a named volume for recordings. docker compose down preserves this volume.
* Private server deployments should serve the built frontend and API at one origin. This prototype allows loopback hosts only. Before any remote use add authentication, per-user storage and deletion authorization, TLS, explicit trusted host and origin lists, quotas and a durable job queue. For a GPU server use a CUDA-compatible base with a matched Torch build and GPU passthrough. For a private Docker Space use its configured port and persistent private storage only after these controls and permission for remote processing. No hosted deployment is provided.

### Project map

Read PROJECT_STATUS.md for evidence, docs/API.md for routes, docs/Report.md for the project report and docs/Research.md for sources. The documentation directory also includes the synopsis, requirements, architecture, paper draft, browser slides, viva practice and demonstration guide. Open the presentation locally in a browser. Use left and right arrows or print to PDF.


## Live neural browser and research training update
Open https://convert-whisper-to-voice.vercel.app, choose Hindi or English ASR + TTS, record/upload a clip, then review the editable transcript and regenerate if needed. The first Hindi model download is about 141 MB plus the VITS voice model; English recognition uses a 57 MB model. Neural TTS synthesizes a different voice. Direct acoustic models stay unavailable until checkpoint-bound held-out evaluation succeeds. Use Dataset Studio to collect and privately export genuine paired recordings. See PROJECT_STATUS.md and docs/Pretrained-models.md for verified tests, citations and CUDA setup.

- [Hindi ASR acoustic adaptation](docs/HindiASRAcousticAdaptation.md): completed synthetic experiment; rejected a weaker held-out checkpoint, preserving the deployed model.

- [Compact Hindi recognizer screen](docs/CompactHindiResearchScreen.md): local academic validation; current model retained, 5% WER remains a research target.
