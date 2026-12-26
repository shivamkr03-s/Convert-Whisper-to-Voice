# SwarAI: synthetic Hindi direct-conversion pilot

## Research question and caveat

Can direct neural acoustic mapping improve the intelligibility of Hindi utterances when periodic excitation is removed? This experiment uses simulated pseudo-whisper input, not human whispered Hindi. The trained direct checkpoints are experimental and intentionally separate from the real-data model gate. No speaker-identity, naturalness, clinical or real-world conversion claim is justified.

## Data and reproducibility

The 160-pair dataset was constructed from normal Hindi audio in `SPRINGLab/IndicVoices-R_Hindi`, revision `8f9913669e3505acd38b97fa38bd027f49afeeef`, derived from [AI4Bharat IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r), CC BY 4.0. Deterministic noise-excited LPC removes the periodic residual while retaining a spectral-envelope approximation. No authentic whisper recordings are synthesized or claimed. Source hashes, transcript, license and pseudonymous speaker split are recorded in the separate dataset package. All normal and pseudo-whisper clips are mono PCM16 at 16 kHz. 160 pairs, 320 unique WAV files, 69 source speakers, 821.96 seconds of normal speech. Train 97 pairs/43 speakers; validation 32/13; held-out test 31/13. All splits are speaker-disjoint. The dataset is small (13.7 minutes); it is a reproducible feasibility pilot, not a production training corpus.

## Models and protocol

- CNN + bidirectional LSTM: supervised log-Mel input to acoustic mapper.
- Conformer: convolution and self-attention acoustic mapping.
- Proposed: frozen WavLM hidden representation plus log-Mel and projected ECAPA speaker embedding, Conformer mapper.
- Auxiliary F0/voicing regression/classification contributes to training; HiFi-GAN consumes predicted Mel only. The available HiFi-GAN checkpoint is trained on LJSpeech, so it may not generalize to Hindi or preserve speaker identity.
- Training: PyTorch 2.6.0 CPU, 10 epochs, configured width 128, dropout .22, three layers, batch size 4, gradient accumulation 2, AdamW learning rate 1e-4, seed 2027, validation-selected best checkpoint. CUDA is optional; no GPU use is claimed in this pilot.
- Evaluation: identical 31 synthetic test utterances of 13 held-out speakers; Hindi ASR word/character error, ECAPA cosine to matching normal utterance, DTW MFCC distortion proxy, voicing decision error, jointly voiced F0 RMSE, runtime. These are not human listening scores. WER/CER can exceed 100% because of insertions. MOS, PESQ, STOI not evaluated. The fixed test dataset SHA256 is `410818a3a53407626e12cd05bf6b48eda87b4da22084073a4986f7df78fdb473`.

## Recreate or audit the simulation corpus

The archived dataset is the exact input used here. For an independent reconstruction, run `python -m scripts.generate_synthetic_hindi --output <private-directory> --count 160`; it refuses to use a changed source revision. The remote row service and availability may differ, so compare source hashes/manifests before calling it the same dataset. Run `python -m scripts.audit_synthetic_hindi --data <private-directory>` to audit format, uniqueness, speaker disjointness, and signal-level proxies.

## Exact training and evaluation commands

After installing the pinned packages and public model components described in README, place the private dataset in a directory containing metadata.csv and provenance.json. Example using a project-local interpreter and PowerShell:

```powershell
$py = ".\.venv\Scripts\python.exe"
$data = "C:\SwarData\pseudo-hindi"
& $py -m scripts.download --pinned asr tts hifigan wavlm ecapa
foreach ($mode in 'baseline','conformer','proposed') {
  & $py -m ml.train --mode $mode --data $data --synthetic --epochs 10
  & $py -m ml.evaluate --mode $mode --data $data --synthetic --speaker --asr
}
foreach ($mode in 'whisper','gain','dsp','regen') {
  & $py -m ml.evaluate --mode $mode --data $data --synthetic --speaker --asr
}
& $py -m scripts.check_research_inference --data $data --modes baseline conformer proposed regen --output results/api-smoke.json
```

The synthetic train/evaluation jobs resume only matching data/config and use per-mode locks. Preserve best.pt and last.pt together. Do not copy synthetic weights into `models/baseline.pt`, `models/conformer.pt` or `models/proposed.pt`. Real methods require real consented pairs and checkpoint-bound real held-out evaluation. Source data, recordings, downloaded weights and checkpoints are excluded from GitHub.

## Local demonstration

Build with `npm.cmd run build:research` in frontend and run `start_project.bat` (FastAPI at 127.0.0.1:8000). The local experimental dropdown is enabled for a matching finite held-out evaluation report. The label **synthetic pilot** is not a quality seal. A valid waveform does not establish speech quality. The Vercel static web version can run browser ASR/TTS and DSP; it cannot serve a local PyTorch checkpoint. For the local pilot, restore the private evaluated checkpoints under `results/<mode>-synthetic/` with each metrics.json. Install the public components once; no real audio is transferred. The ASR–TTS model synthesizes another voice and can misrecognize words.

## Next study

Collect consented *real* paired Hindi normal/whisper data across diverse speakers, train on a much larger corpus, use an appropriate multilingual neural vocoder, tune on validation only, and evaluate unseen speakers with real paired references. Report raw-whisper, gain, DSP, ASR–TTS and direct-conversion controls, ablations, transcription error and human listening ratings. Never treat synthetic pilot results as real whisper conversion accuracy.

## Observed outcome (27 December 2026)

All three direct models trained for ten CPU epochs and completed the frozen test evaluation. Their WER values were 153.44% (CNN-BiLSTM), 114.25% (Conformer), and 125.42% (WavLM + ECAPA + Conformer). The raw pseudo-whisper control was 46.79%, gain normalization 44.66%, and DSP 48.69%. The direct mappings **did not outperform** the simple controls. Speaker cosine was approximately zero or negative for all three direct methods. This is a negative pilot result and not a validated conversion model. The best direct validation loss was the proposed model, but the Conformer had the lowest direct WER; loss alone did not predict intelligibility. See [the actual report](PilotResults.html) and [CSV](PilotResults.csv). All three direct pilot models and Hindi ASR–TTS produced valid WAV output through the local FastAPI endpoint in a one-clip smoke test; this verifies the pipeline, not quality.

The additional ASR–TTS regeneration control completed all 31 held-out synthetic utterances: output WER 65.08%, CER 46.84%, ECAPA cosine 0.1251, F0 RMSE 73.01 Hz and CPU RTF 5.68. This alternative was more intelligible according to ASR than any learned direct pilot, but worse than raw/gain/DSP controls, and does not preserve the original identity. The separately deployed browser model uses different recognition weights/runtime and is not measured by this local benchmark.
