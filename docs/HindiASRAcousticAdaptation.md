# Hindi ASR acoustic adaptation: synthetic-only experiment

## Reproducibility and scope
The 400 licensed Hindi pseudo-whisper pairs described in [ExpandedHindiSyntheticPilot.md](ExpandedHindiSyntheticPilot.md) retain 337 training, 32 validation and 31 frozen test items (128/13/13 disjoint speakers). Inputs are generated from normal speech, not genuine human whispers. The dataset metadata SHA-256 is `995afc9759e93d5fc4499c10df801e5e9798022c36090c3abb9dd21d9eff6748`.

The local NVIDIA GeForce RTX 3050 6GB GPU trained the final two encoder layers and normalization (6,304,768 parameters) of [Collabora Whisper-base Hindi](https://huggingface.co/collabora/whisper-base-hindi) (CC BY 4.0, revision `d2ec6a0cc6f6c2412391f0ddf7e50dddaa1d7a34`, base SHA-256 `48b504ee7f79fae6d9e0bfd165831d2b6476b4e7018ce08d6e97399f344c2916`). Decoder frozen, AdamW, fp16 autocast, accumulation eight, 20% normal-speech replay. Hindi transcription, no timestamps, beam four, identical conditioning and normalized Unicode WER/CER. A first run at 5e-5 was interrupted during its second epoch (first validation WER 39.20%, baseline 33.18%). Its report was preserved; no checkpoint selected. A fresh, lower-rate run at 5e-6 completed both epochs.

| Variant | Validation WER | Validation CER | Held-out WER | Held-out CER |
|---|---:|---:|---:|---:|
| Frozen base | 33.18% | 19.82% | 48.22% | 29.35% |
| Epoch 1 (validation-selected) | 32.96% | 18.70% | 59.14% | 34.61% |
| Epoch 2 | 38.31% | 24.18% | Not tested | Not tested |

Training times: 43.38s and 35.80s (epochs 1–2). Held-out decoding: 49.34s baseline, 50.02s candidate. The selected checkpoint hash was independently checked. Generation configs have matching Hindi decoder controls; no candidate was activated. The 10.93 percentage-point increase in held-out WER is a negative result despite a small validation improvement. **Reject the adapted checkpoint; retain the existing deployed recognizer.** The baseline above is this experiment's full precision checkpoint/decoder, not the separate browser quantized incumbent or local small recognizer.

Use `python -m scripts.run_hindi_asr_adaptation --data <private-expanded-data> --base-data <private-original-data> --model <private-model-directory> --run <fresh-private-run-directory> --learning-rate 5e-6` with the existing project Python environment; the wrapper verifies model bytes, preserves partial downloads, locks runs, and never uploads recordings or checkpoints. Never select deployment models on repeated test-set tuning. Only aggregate results and code are published; source recordings, transcripts and adapted weights remain private. Real Hindi whisper accuracy, same-speaker tone, mobile latency, and quality improvements are not established by this experiment. Prior verified browser and GPU optimizations remain in place. A new genuine-consented Hindi evaluation set is the next meaningful quality gate.
