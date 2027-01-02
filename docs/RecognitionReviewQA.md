# Hindi recognition and draft review • 2 January 2027

Start with Hindi, Compact and Adaptive. Keep review enabled. Listen beside the editor before accepting any change. For a difficult phrase, **Check with Hindi Small** requests a different 181 MiB recognizer on first use. It keeps the existing text and shows any conflicting reading. A model agreement cannot confirm names, negatives or numbers. Do not infer original speaker identity from synthesized speech.

## Paired interference diagnostic

The same eight Hindi utterances, reference texts and injected interference were used on both sides of this test. The baseline was 68f8887. Both runs used the pinned Compact Hindi Q8 weights in the bundled Whisper WASM runtime on Chromium 158 with two threads. This isolates the first full-clip Hindi pass, before any retries or user edits.

| Measure | Original | With steady hum reduction |
|---|---:|---:|
| Word edits / 109 reference words | 43 (39.45%) | 31 (28.44%) |
| Character edits / 525 reference characters | 118 (22.48%) | 102 (19.43%) |
| First decode after initialization | 59.7 s | 63.1 s |
| Median of remaining seven decodes | 39.2 s | 38.8 s |

Four clips had fewer word errors, two were unchanged and two worsened. The largest gain came from one utterance. These small synthetic results cannot predict accuracy for genuine whispers. Neither model was retrained. The shared CPU ran concurrent workloads, so timing excludes download and initialization and should not be used to predict phone performance.

| Source row | Word edits before | Word edits after |
|---|---:|---:|
| 1 | 2 | 1 |
| 2 | 11 | 0 |
| 4 | 7 | 8 |
| 10 | 9 | 8 |
| 11 | 6 | 6 |
| 20 | 4 | 5 |
| 27 | 2 | 1 |
| 29 | 2 | 2 |

### Reproduction

Use the train rows above from [SPRINGLab/IndicVoices-R_Hindi](https://huggingface.co/datasets/SPRINGLab/IndicVoices-R_Hindi/tree/8f9913669e3505acd38b97fa38bd027f49afeeef), derived from AI4Bharat IndicVoices-R under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These public diagnostics are separate from project held-out scores. Use the normalized reference when available. Generate 16 kHz LPC pseudo-whispers with the process function in scripts/generate_synthetic_hindi.py and seed 20270000 plus row index. Decode signed 16-bit samples divided by 32768. Add the following to each sample at time t in seconds, with no extra quantization.

    0.09 sin(2π × 50 t) + 0.05 sin(2π × 100 t)

Run conditionHindiWhisper then normalizeChunk and transcribe in Hindi with translation disabled. In the second run insert recognitionInput before conditioning. Score per-utterance edit distances, summing edits and reference lengths before division. Use case-folded NFC text, replace non-letter, non-mark and non-number characters with spaces, then collapse whitespace. Character scoring counts Unicode code points including internal spaces.

The new filter passed all eight unmodified pseudo-whispers and eight corresponding ordinary clips through unchanged at the sample level. It looks for stable mains tones and harmonics. Drifting hum, competing speakers and general background noise remain challenging. Synthetic steady hiss detection can miss variable noise.

## Release checks

- All 37 Python tests and 10 scripts/check_*.mjs checks passed. TypeScript, local research and hosted Vite builds passed.
- Chromium ran at 375 and 1366 CSS pixels. A simulated microphone exercised recording, pause and resume. An inverted stereo upload survived downmix. Offline Instant playback and download produced 83,505 samples at 16 kHz.
- A pure 50 Hz input stopped before requesting weights. The browser surfaced a simulated HTTP 503. Cancellation and a retry proceeded to real Compact inference. Local test mirrors served verified weights so no private audio left the device.
- All three published residual mapper checkpoints matched the manifest and returned finite CPU outputs with simulated feature tensors. Full WavLM, ECAPA and vocoder inference was outside this check.
- A simulated worker delivered a delayed old result after clip replacement. The new editor remained empty. Switching Hindi models, swapping suggestions and restoring edits also passed.
- With the pinned Hindi and English MMS weights and runtime dependencies mirrored locally, a typed bilingual sample generated a 2.638 s WAV and an English sample generated a 2.850 s WAV. Both were mono 16 kHz, peak 0.930 with zero full-scale samples. Playback and download used the same blob URL. These are waveform checks only.

A listening spot check found the English sentence intelligible through its last word. The bilingual clip had an audible voice change and the Hindi name was less distinct. Use the editable transcript and verify names by ear. These two examples do not establish listener accuracy.

The owner's failing recording, a consented real Hindi whisper test set, physical phones, CUDA, and a reliable peak-memory measurement were unavailable. No private recordings, generated audio or model weights are part of this change.

## Additional controls and Hindi Small cache fix

The same eight source rows were also decoded with Compact Hindi under two controls. All 16 control transcripts were identical before and after the change. The unmodified synthetic pseudo-whispers had 30 word edits (27.52% WER) and 102 character edits (19.43% CER). Ordinary Hindi speech had 17 word edits (15.60% WER) and 28 character edits (5.33% CER). The separate English TTS round trip returned all nine reference words on one sentence. No held-out speaker or real-whisper claim follows from these controls.

The first Hindi Small comparison stalled for over nine minutes at the last status shown during verification and persistent storage. The same stall reproduced with Small selected directly. The new worker verifies the pinned digest, then streams the model to a dedicated browser cache in 1 MiB chunks. Cache reads and writes have finite waits. A blocked store can no longer prevent using the verified model in this session. A first-use download may be needed again after this storage change. The regression suite covers blocked storage, rejected writes and byte preservation.

Once Small could finish decoding, its first word on one clip contained malformed UTF-16. Swapping it into the editor caused the transcript download link to throw a URI error. The editor now marks damaged tokens with […] and requires correction before speech synthesis. Text export also handles malformed pasted text. Tests cover the invalid token, surrounding Devanagari words and digits, valid supplementary characters, a single-word correction and safe download encoding. In a simulated browser response, restoring the prior draft re-enabled generation.
