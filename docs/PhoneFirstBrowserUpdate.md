# Phone-first browser quality and latency update (27 December 2026)

## Device-independent conversion

The hosted website has two on-device paths, neither requiring a laptop or a remote GPU:

- **Instant enhancement (DSP)**: no neural model download; the input's speech waveform is retained with controlled synthetic voicing and conservative noise gating. No words are decoded or re-generated. This is enhancement, not a guarantee of reconstructed natural voicing or original speaker tone.
- **AI voice regeneration (ASR + TTS)**: automatic full-context recognition, bounded retry on suspicious transcripts, and explicit review when a warning is raised. The synthesized voice is not the original speaker. Hindi and English model data may need an initial browser download. Repeated same-stage conversions reuse the existing model worker. Unsupported shared-memory devices are directed to Instant enhancement before downloading the compact recognizer.

On narrow screens and offline or shared-memory-incompatible browsers, Instant enhancement is initially selected. Users may explicitly select AI. The three larger trained synthetic research architectures remain optional local GPU experiments; they are **not** presented as mobile inference or independently validated Hindi models.

The responsive interface brings input, modes, timing, playback and transcript actions into one mobile workflow. An installable manifest and a versioned service worker cache only public app-shell resources (HTML, hashed JS/CSS, app icons and manifest), not audio, API requests, external model downloads, or private data. Standard secure browser access is required for microphone recording. The instant mode can open from the cached app shell after an initial online visit; neural first-use downloads are still necessary and storage eviction is possible.

## Verified results

### Instant enhancement: real English clips

The same eighteen licensed genuine English whispers from the external evaluation set (three speakers, 58.70 seconds total) were downsampled to 16 kHz for both the old and new browser DSP. All eighteen new outputs retained the exact sample count and were non-silent and unclipped.

| Diagnostic | Previous DSP | New content-first DSP |
| --- | ---: | ---: |
| Mean source-to-output sample-domain cosine | 0.585 | 0.820 |
| Mean local conversion wrapper time (desktop Node) | 13.4 ms | 15.3 ms |
| Exact-duration outputs | 18/18 | 18/18 |

Waveform cosine here measures source-signal retention, **not speaker-embedding similarity, human intelligibility, WER, or tone restoration**. The new algorithm trades a small desktop compute cost for greater source retention; this is not a physical-phone runtime measurement. No audio or transcript was published. See the [external benchmark](ExternalRealWhisperBenchmark.md) for dataset provenance and license. The reusable regression is scripts/check_browser_enhance.mjs; providing the local licensed corpus directory as its optional argument reproduces the diagnostic comparison.

### Actual browser Hindi ASR diagnostic

Three frozen held-out synthetic Hindi pseudo-whispers from distinct speakers in the previously licensed pilot were selected because the previous pause-aware strategy used two passes. The same compact browser Whisper WASM model was compared warm, with model download and initialization excluded from timings. Actual browser measurements:

| Fixture | Input sec | Reference words | Old word errors | New word errors | Old recognition sec | New recognition sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5.152 | 12 | 3 | 3 | 24.17 | 12.53 |
| B | 5.546 | 10 | 7 | 4 | 32.63 | 12.32 |
| C | 5.729 | 5 | 5 | 4 | 23.97 | 12.80 |
| Total | 16.427 | 27 | 15 | 11 | 80.77 | 37.65 |

WER: 55.56% to 40.74% on this small selected synthetic diagnostic subset, with 53.38% less recognition time. All three used one instead of two passes. This is not a representative population estimate; real Hindi whisper data, mobile hardware timings, and end-to-end naturalness are not validated. Warning heuristics did not flag all remaining word errors; a user should still check the transcript when semantic fidelity is critical.

### Browser and regression tests

- 375px phone viewport, content width and scroll width both 360px (no horizontal page overflow).
- Actual instant conversion in browser: synthetic non-speech test signal 2.00 seconds input, 2.00 seconds generated, both audio players ready, no alert.
- The hosted shell successfully reloaded with its local origin server stopped; the cache policy is independently exercised by scripts/check_hosted_shell.mjs.
- 33 Python regression tests and portable/hosted speech, method, lifecycle, content retention and privacy cache checks passed.

These tests support the delivery of a functional mobile browser prototype. They do not establish zero ASR errors, real Hindi speaker identity preservation, or universal compatibility on physical phones. Genuine paired Hindi recordings remain the research blocker.
