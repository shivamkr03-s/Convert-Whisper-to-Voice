# Independent external real-whisper tone benchmark

**English only; this is not evidence of Hindi real-whisper quality.**

The [Expresso research corpus](https://speechbot.github.io/expresso/) provides genuine recorded whispered and neutral read speech. A fixed subset was obtained from [the read-speech dataset](https://huggingface.co/datasets/ylacombe/expresso), CC BY-NC 4.0, and stored only in a private local noncommercial research folder. Six verified same-speaker, same-sentence-ID, exact-transcript pairs per speaker were selected from three speakers (18 pairs). Unmatched rows were excluded. The dataset is external evaluation only: no training, parameter tuning, or raw audio publication. This is a small exploratory cross-language check, not a statistically representative test.

All five methods were evaluated against the genuine normal utterance on the existing RTX 3050. Checkpoint selection remains the original frozen synthetic Hindi validation selection. Speaker embeddings (ECAPA) and pitch/voicing/cepstral differences use the existing acoustic metrics, with duration alignment. F0 RMSE is computed only on mutually voiced aligned frames and does not characterize unvoiced regions.

| Method | Speaker cosine ↑ | F0 RMSE Hz ↓ | Voicing error ↓ | MFCC distortion proxy ↓ | Real-time factor ↓ |
|---|---:|---:|---:|---:|---:|
| Raw real whisper | 0.189 | 98.56 | 0.673 | 53.86 | 0.000 |
| Harmonic DSP | 0.113 | 75.34 | 0.463 | 51.49 | 0.006 |
| CNN + BiLSTM residual | 0.164 | 96.67 | 0.597 | 54.57 | 0.063 |
| Conformer residual | 0.165 | 165.27 | 0.627 | 49.94 | 0.056 |
| WavLM + ECAPA + Conformer residual | 0.166 | 169.64 | 0.624 | 49.79 | 0.122 |

## Interpretation

None of the learned residual methods improved speaker cosine over the original whispered input on this small real-English test (0.189 baseline versus 0.164–0.166). DSP was better on measured pitch and voicing but had the lowest speaker cosine. The Conformer and proposed method reduced the cepstral distortion proxy while having large pitch errors. These conflicting results show why matched duration alone does not establish same-tone restoration. No human listening study or English WER was run. Do not convert cosine values into percentage voice identity. Do not promote any checkpoint to a real-Hindi validated model on this evidence.

The [CLARIS Hindi study](https://vineet-gandhi.github.io/assets/pdf/Whisper_to_Speech_CHI_2026.pdf) reports 8.9 hours of actual Hindi whispered speech, but a publicly licensed downloadable Hindi paired-normal dataset and compatible Hindi checkpoint were not verified. Existing public Hindi ASR speech corpora contain normal rather than whispered speech. To validate genuine voice preservation, collect consented same-speaker Hindi normal/whisper pairs; the existing intake gate prevents English external data from being mistaken for Hindi training.

## Reproduce

1. Fetch the fixed external subset in a non-synced private directory, only for noncommercial research.
2. Run the existing verified synthetic checkpoints on that subset. Keep speech data out of Git.

```text
python -m scripts.fetch_expresso_eval --output PRIVATE_EXTERNAL_DIR
python -m scripts.evaluate_external_whispers --manifest PRIVATE_EXTERNAL_DIR/manifest.json --output results/external-real-english-tone.json
```

Private acquired manifest SHA-256: 11785ae7befda4b7278470dbef3d09643d851223012902f5e931ccb2686682d7. Aggregate metrics only are published. All real-Hindi model readiness gates remain disabled.
