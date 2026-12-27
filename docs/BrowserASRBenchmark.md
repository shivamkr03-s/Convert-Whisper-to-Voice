# Browser ASR adaptive full-context diagnostic

**Scope:** Three licensed synthetic Hindi pseudo-whisper held-out clips, not real Hindi whisper and not a physical phone test. This isolates an interaction bottleneck: a complete utterance with natural pauses was previously decoded using multiple fixed-context Whisper WASM calls.

The frozen clips were deterministically selected from the test split by taking the first three distinct speakers with at least two legacy pause-based spans. All audio remained on the local machine during the test. The clips derive from SPRINGLab/IndicVoices-R_Hindi (CC BY 4.0, revision 8f9913669e3505acd38b97fa38bd027f49afeeef), with synthetic whisper processing. The same compact Hindi base Q8 recognizer and two WASM threads ran both paths in the desktop browser, using the same gain normalization. Model download and initialization were excluded; word errors were measured as word-level edit distance after NFC normalization, lowercasing and punctuation replacement. This is a small diagnostic subset, not a representative sample or independent validation.

| Frozen clip | Input (s) | Reference words | Legacy passes / errors / seconds | Adaptive passes / errors / seconds |
|---|---:|---:|---:|---:|
| iv-r-000178 | 5.152 | 12 | 2 / 3 / 24.17 | 1 / 3 / 12.53 |
| iv-r-000213 | 5.546 | 10 | 2 / 7 / 32.63 | 1 / 4 / 12.32 |
| iv-r-000249 | 5.729 | 5 | 2 / 5 / 23.97 | 1 / 4 / 12.80 |
| Total | 16.427 | 27 | 6 / 15 / 80.77 | 3 / 11 / 37.65 |

Warm recognition time decreased 53.4% on this subset (2.15x faster). Aggregate word error rate decreased from 55.56% to 40.74%, a 14.81 percentage-point reduction. These figures must not be generalized to unseen real whisper or mobile hardware.

The adaptive path retains all samples in one full-context pass. If the transcript exhibits obvious loops, missing timestamp coverage, unsupported scripts or implausible word density, it can retry up to three pause-aware segments and require transcript review. The ordinary fast mode makes one pass only. None of these three clips triggered the warning, despite the 11 remaining errors. These safeguards are **not confidence estimates and cannot guarantee word fidelity**. Exact speech conversion should use a checked transcript; Instant enhancement is a separate DSP mode that does not infer or replace words. First-use model downloads, speech synthesis time, speaker identity and naturalness are outside this recognition benchmark.
