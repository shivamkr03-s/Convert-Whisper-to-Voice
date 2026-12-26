# SwarAI project status — 26 December 2026

## Deployed architecture and verification

- Source repository: https://github.com/shivamkr03-s/Convert-Whisper-to-Voice
- Production website: https://convert-whisper-to-voice.vercel.app
- The Vercel deployment serves a static browser app. Audio is processed in the tab; there is no public GPU server. Model weights are fetched on first use.
- Hindi neural regeneration: Collabora's Hindi-adapted Whisper base (GGML, whisper.cpp) → editable Devanagari transcript → Meta MMS VITS Hindi TTS. **Compiled local browser regression passed**: generated Hindi test phrase `नमस्ते, आज मौसम अच्छा है।` was recognized as `नमस्ते आज मौसम अच्छा है` and rendered a nonempty, downloadable 16 kHz WAV. This is a synthetic clean-speech smoke test, not a real whisper benchmark; no identity, WER/MOS or generalization guarantee.
- English neural regeneration: complete compiled-browser smoke test returned a transcript and output WAV; a proper name was initially misrecognized. Editing the transcript and regenerating produced another nonempty WAV. This supports a correction workflow, not perfect transcription.
- DSP fallback: previous live browser synthetic WAV upload and conversion passed; the mode modifies the signal and is not a learned whisper-restoration algorithm.
- Dataset Studio: records consenting pseudonymous speakers normal and whispered versions of thirty pilot Hindi prompts, exports private JSON. The importer and split validator passed isolated synthetic fixture tests; fixtures were never used for training.
- Direct models: CNN–BiLSTM, Conformer, WavLM + ECAPA + Conformer architecture and training code are present, but **no actual paired dataset or trained checkpoints yet**. The local backend will not advertise these methods until held-out evaluation with WER, CER and speaker similarity is bound to the exact trained checkpoint.
- GPU setup: RTX 3050 Laptop GPU (6 GB) detected; Python 3.11.9 installed separately. The official CUDA PyTorch wheel is being downloaded in resumable verified fragments. GPU training is not yet verified; the environment setup checks CUDA and actual model forward/backward operations before training. Keep the laptop online during the setup.
- Related research: CLARIS reports Hindi whisper restoration, but its downloadable weights folder contains English wTIMIT and TORGO checkpoints, not the Hindi adaptation. FlowW2N studies synthetic-whisper training and English benchmarks; do not falsely label unverified checkpoints as a trained Hindi model.

## Run locally

Use setup.bat for an NVIDIA CUDA-capable environment, or setup.bat --cpu explicitly. The resumable CUDA installer is scripts/setup_cuda_resumable.py. Run python -m scripts.verify_gpu_architectures after installation; this is only a forward/backward smoke test.

Collect consented recordings using the Dataset Studio, export privately, import using scripts/import_browser_pairs.py, and validate/train using train_all.bat. See docs/Pretrained-models.md for exact commands and citations. The original 500-sentence text CSV remains intact. A pilot with one speaker is not deployable; collect real, independent speakers and evaluate on held-out data.

## Remaining research evaluation

Report real whisper test data provenance, speaker-disjoint train/validation/test splits, CER/WER, mel distortion, speaker embedding cosine, latency and memory; compare against whispered input, gain, DSP and ASR/TTS regeneration. Only measure MOS with real consented listening studies; don't invent empirical results. A single synthetic spoken-sentence test cannot establish whisper conversion quality.

## Compact recognizer update
Hindi Q8_0 browser recognizer downloads 78 MiB instead of approximately 141 MiB; verified SHA-256 before caching. Prior downloaded full Hindi models remain supported. Compiled browser smoke test using synthesized Hindi speech transcribed the expected phrase correctly and produced a 2.40-second 16 kHz WAV; first full conversion including model download took 88.885 seconds on the test connection. Repeat conversion with cached weights took 20.707 seconds and produced a valid 2.27-second WAV with the same transcript. These are single synthetic clean-speech tests, not a universal speed or whisper-quality guarantee.
