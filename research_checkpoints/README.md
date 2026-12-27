# Public synthetic Hindi residual mapper checkpoints

Three selected SwarAI mapper checkpoints, made public with the project author's approval. These are **research pilots trained on synthetic pseudo-whisper audio only**, not real-whisper-validated or original-voice models. No raw voice recordings, transcript manifests, personal data, credentials, or third-party pretrained component weights are included.

Training source: [SPRINGLab/IndicVoices-R_Hindi](https://huggingface.co/datasets/SPRINGLab/IndicVoices-R_Hindi), derived from [AI4Bharat IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r), CC BY 4.0 ([license](https://creativecommons.org/licenses/by/4.0/)); normal speech was processed into deterministic noise-excited LPC pseudo-whispers. Source revision and dataset digest are in manifest.json. Training, testing, and limitations are described in [the benchmark report](../docs/DirectModelAblation.md). The original contributors retain rights; no additional blanket redistribution license is asserted for SwarAI. See ../LICENSE and ../THIRD_PARTY.txt.

## Run in the local workspace

1. Clone the repo and use the existing setup.bat / Python 3.11 environment.
2. From the project root, run `.venv\Scripts\python.exe -m scripts.download --pinned asr tts tts_en hifigan wavlm ecapa` (review each third-party license first).
3. Run `.venv\Scripts\python.exe -m scripts.install_published_pilots` to copy the exact hash-checked experimental checkpoints into the local results folders. Existing differing files are never overwritten.
4. Run start_project.bat, open http://127.0.0.1:8000 and select a residual synthetic pilot. They remain separate from the unavailable real-paired methods.

Vercel hosts the browser DSP / ASR-TTS experience only, not PyTorch GPU inference. Never claim these synthetic test scores measure real whisper accuracy.
