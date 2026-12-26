# SwarAI project status

26 December 2026 · Local development snapshot

| Feature | Implementation | Evidence | Remaining dependency or limitation |
|---|---|---|---|
| Prompt import | 500 unique Hindi sentences, HI0001 through HI0500 | Python uniqueness and sequence checks passed | Text only. No participants or human recordings supplied. |
| Portable HTML | React recorder, upload, two players, browser synthesis and download | Lightweight TypeScript check, Vite build and Node WAV checks passed | Browser file access was blocked during inspection. Microphone, playback, visual layout and mobile behavior unverified. |
| Lightweight server | Python, NumPy, SQLite, threaded jobs, analysis, dataset export and history | Eight unit tests plus a same-process HTTP smoke check passed | Separate browser connection timed out. No independently verified interactive session. |
| Full stack | FastAPI, React, Tailwind, WaveSurfer.js, Recharts, training and evaluation code | Python syntax checks only for neural and FastAPI modules | npm registry inaccessible. Full TypeScript check could not resolve WaveSurfer or Recharts locally. Full install, Docker and pytest suite pending. |
| Regeneration | Faster-Whisper and Hindi MMS VITS integration | Model sources reviewed | Runtime dependencies and TTS weights missing. No Hindi output verified. |
| Direct models | Three PyTorch mappers, pitch and voicing heads, matching vocoder transform, DTW and training tools | Training code and model test cases included | No paired samples or trained checkpoints. CPU and GPU inference, overfit and vocoder tests pending. |
| Performance | Loss curves and metrics from result files | No empirical speech results | No human MOS, WER, duration or identity claim. No sample-synchronous PESQ or STOI. |
| Submission | Report, synopsis, survey, SRS, diagrams, 17 HTML slides, IEEEtran source, demo and viva notes | Content and source checks | No PDF or PowerPoint export. LaTeX compilation and slide rendering unverified. |

## Scope differences

The converter doubles as the landing page. Navigation and major controls support Hindi and English. Some technical labels and errors remain English. Only Hindi speech is configured. Portable mode provides the converter and research page. Use the server edition for the dataset, saved history, analysis and model panels. Python's sqlite3 module provides local persistence. There is no SQLAlchemy layer, PostgreSQL adapter, user login or multi-tenant hosting. JSON transports base64 audio. The renderer uses fetch. Jobs are memory-resident. Training logs and metrics use JSON and TensorBoard. Loss curves show validation Mel error and log-pitch loss rather than acoustic accuracy.

Low periodicity provides a clue about whispering. There is no trained whisper classifier, formant tracker, live latent visualization, emotion reconstruction, user voice cloning or verified real-time mode. Auto-conversion starts after a clip ends. Streaming WebSockets, online adaptation, quantization and mobile deployment remain future work. Speaker and content consistency losses are not implemented. The app relies on a trusted local operator. Delete exported copies, feature caches and derived models separately when a participant withdraws.

## Verification commands

Run from the project root. The first two require Python and NumPy. The Node check uses native TypeScript stripping in recent Node versions. The pytest suite requires the full environment.

~~~powershell
python -m unittest tests.test_core -v
python -m scripts.check_preview
node scripts/check_portable.mjs
python -m pytest -q
~~~

Test the microphone with and without permission, check pause and resume, verify player seek and download, inspect the mobile layout, compare the Hindi transcript to a consenting speaker's recording and check deletion. Test GPU memory with short clips before increasing sequence length. Follow the pilot protocol in README.md and archive the model revision IDs and exact export for each experiment. No audio was sent to an external model service.
