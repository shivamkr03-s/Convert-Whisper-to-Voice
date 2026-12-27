# Interactive Hindi recognition experiment

**Synthetic pseudowhisper only.** This experiment does not establish real Hindi whisper accuracy or original-speaker reconstruction. It evaluates the ASR stage, not the three direct conversion mappers or the hosted browser model.

Existing CPU INT8, beam 4, pause-aware chunking was compared with CUDA FP16 on the identical locally installed model. Whole-clip gain-normalized beam 8 was chosen on the validation split (10 distinct validation speakers), then tested once on the frozen 31-utterance, 13-unseen-speaker synthetic test split. No held-out test tuning or user recordings were used.

| Split | CPU WER | GPU WER | CPU CER | GPU CER | CPU elapsed | GPU elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 43.24% | 33.78% | 25.11% | 18.76% | 43.59s | 7.34s |
| Held-out test | 47.74% | 43.47% | 28.29% | 24.82% | 125.72s | 18.31s |

RTX 3050 measured elapsed times include model initialization; they are not isolated per-clip latency and do not generalize to mobile browsers. The remaining 43.47% word error rate on synthetic held-out data is substantial. The confidence and repetition warnings are conservative review heuristics, not calibrated confidence estimates.

The interactive local app now selects this GPU recognizer when available and falls back to the existing CPU decoder if GPU initialization fails. The fixed reference benchmark decoder remains unchanged. The public hosted browser uses a different compact WASM recognizer and does not inherit these GPU accuracy or speed figures. The browser and local paths smooth synthesis segment joins; neither ASR/TTS path preserves original speaker identity.

Reproduce with the consent/provenance-checked synthetic dataset and installed ASR model:
```text
python -m scripts.compare_interactive_asr --dataset PATH_TO_SYNTHETIC_DATASET --output results/interactive-asr-heldout.json
```
