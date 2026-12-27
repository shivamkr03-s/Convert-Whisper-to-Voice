# Compact Hindi browser recognizer: additional error reduction

The existing 78 MiB quantized Collabora Hindi-base WASM recognizer was compared with the same model plus gentle low-frequency emphasis (1st-order 1200 Hz low-pass, added at 0.7x). The filter operates only on the copy sent to the recognizer; the original audio remains unchanged. A separate local GPU validation study selected this family of preprocessing; the browser was then measured independently with the identical compact model and actual browser WASM calls.

Six fixed, distinct-speaker synthetic Hindi pseudo-whispers were chosen deterministically (first three distinct speakers from each validation and test partition). These are from the licensed synthetic pilot, not genuine Hindi whispers. Both paths used the same one-pass decoder, two WASM threads, and NFC/punctuation word-edit scoring. Model loading/download are excluded.

| Split / clip | Reference words | Existing errors | Conditioned errors | Existing seconds | Conditioned seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation 1 | 15 | 1 | 1 | 14.22 | 13.10 |
| Validation 2 | 8 | 9 | 8 | 12.75 | 13.11 |
| Validation 3 | 18 | 4 | 4 | 13.34 | 13.43 |
| Test 1 | 2 | 3 | 2 | 12.03 | 11.94 |
| Test 2 | 12 | 0 | 0 | 12.59 | 12.32 |
| Test 3 | 8 | 6 | 5 | 12.30 | 12.68 |

- Validation WER: 34.15% to 31.71%.
- Held-out test WER: 40.91% to 31.82% (9 to 7 word errors over 22 reference words).
- Warm aggregate test recognition time: 36.92 to 36.94 seconds. No model download increase.
- These six selected synthetic samples are a small diagnostic rather than a robust population estimate. Warning heuristics remained false even for incorrect words. No real Hindi or physical-phone accuracy was established.

The existing compact Hindi model is retained. Adaptive Hindi mode applies the measured preprocessing and retains the prior bounded retry/review safeguards; fast mode and English recognition are unchanged.

## Rejected heavier candidate

The 145,458,015-byte [Apache-2.0 GGML Q4_0 conversion](https://huggingface.co/mobilebytesensei/betterflow-whisper-hindi-small-q4_0/tree/6d9c28080fc7db853970e1013f6c5788d51ea63a) of [vasista22/whisper-hindi-small](https://huggingface.co/vasista22/whisper-hindi-small) was downloaded into a private evaluation folder and verified against SHA-256 059de31bd96fc22eaca37af41168e4641354396e02034e6954a5dec0d7fd2cf7. On the first validation clip it produced 10 word errors vs 1 with the compact model, and took 59.38 seconds instead of 14.22 seconds. We stopped this candidate early because the latency and initial error were unacceptable for the requested interactive phone workflow; this is **not** a full-model benchmark. It is not deployed or offered to users.

See [local GPU decoder selection](HindiDecoderSelection.md) for the separate GPU result. Genuine paired Hindi data and speaker-tone validation remain necessary for the final research-grade system.
