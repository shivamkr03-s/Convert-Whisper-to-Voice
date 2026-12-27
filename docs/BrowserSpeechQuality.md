# Browser speech completeness and timing
- Default pause-aware decoding divides recordings only at sustained quiet intervals and processes the full original sample range, in order. Gain/DC normalization is applied separately without removing quiet syllables.
- The existing compact Hindi recognizer remains cached; choose Fast (whole clip) if speed is more important. A recognizer is not guaranteed to transcribe real whispers accurately. Missing chunks stop conversion for explicit text review.
- "Transcribe only" lets the user review or correct text before neural synthesis. Synthesis uses complete, bounded text chunks and concatenates their waveforms; text is not silently truncated.
- "Keep original duration" is on by default. An unusually short automatic result prompts transcript review rather than stretching missing speech. After review, shorter synthesized speech is pitch-preservingly slowed to the input duration using waveform-similarity overlap-add. Longer speech is never cut. This does not restore words that the recognizer failed to identify. Very large duration adjustments can sound slower or less natural.
- The pinned Hindi MMS tokenizer has no Latin letters. Bilingual transcript runs use Hindi or English MMS voices in original order, preventing Latin words from silently disappearing. The English voice may have a different tone and needs a first-use download.
- The Output badge separates actual audio length from conversion processing time.
- Regression checks: `node scripts/check_speech_quality.mjs`, `node scripts/check_web.mjs`, `node scripts/check_portable.mjs`; TypeScript and hosted build pass. No private recordings or transcripts are part of these tests or the repository.

The transcript editor no longer has the prior 500-character cap. Review-only displays the complete recognized text. A separate 4,000-character synthesis budget never truncates it; it tells the user to split long edited passages. Inputs over 30 seconds are rejected rather than silently clipped.

Live browser regression: accepted a 28.51225-second composite of five licensed Hindi validation utterances; the pause-aware recognizer ran all five parts without error and returned 342 transcript characters, including the final reference phrase substantially intact. An independent 1,065-character editor input retained every character and its final marker. This verifies completeness behavior for the tested case, not perfect ASR accuracy.


## Local GPU workspace and hosted handoff (27 Dec 2026)

The hosted method selector lists the three trained residual architectures as explicit **open local GPU workspace** choices. Selecting one preserves the browser input, gives a user-clicked localhost link with an allowlisted method query, and does not send any audio or API requests to the local server. Upload the clip again in the local workspace. The local selector shows only runtime-ready methods, distinguishes residual and legacy synthetic pilots, and separately reports the number of real-pair validated methods. The local backend retains localhost-only access. Startup now reuses an already healthy service instead of launching a conflicting server.

Local regeneration now uses pause-aware, gain-only coverage, full editable transcript review, Hindi-focused local ASR, and separate official Hindi/English MMS TTS for reviewed mixed-language text. English component pinned to c71de0fe7204c83f1c10820a7d696d0b450048ba (CC BY-NC 4.0). No unsupported words are silently removed; output is withheld when automatic transcript coverage or duration is suspicious. Duration matching is pitch-preserving and optional; review is essential, not an accuracy guarantee. The original reference benchmark recognizer and training/evaluation code remain unchanged.

Actual private test (no audio or transcript retained): the previously supplied 8.688 s MP3 yielded 8.688 s valid WAV from each of the three residual methods. A separate reviewed generic mixed-language text synthesis with that duration produced 8.688 s audio and exact submitted text. Actual MP3 review-only produced editable text (accuracy not established); the licensed 28.512 s validation input produced 335-character local transcript and recognized the final phrase's key word. Test-only recordings were not used in training and are not published. Real whisper quality is not validated.

Local Dataset Studio supports an explicit private training export compatible with the intake importer. The export contains consented voice recordings: keep it private and outside synced directories unless separately authorized. Public source and synthetic weights only; no authentic recordings.


### Mobile-first submission interface

The conversion studio presents accessible three-step progress, measured audio duration comparison, GPU model cards, and the verified synthetic benchmark. ASR/TTS now defaults to **Transcribe & review** before generating voice; users can correct uncertain words or explicitly disable review-first. Browser recognition model preparation starts automatically on record/upload and shares one preparation promise; the first transfer still requires network bandwidth, and cache availability depends on browser storage. The selected voice prepares automatically while transcript review is open. No audio leaves the browser. DSP remains usable without neural model downloads. A phone cannot reach a laptop's localhost GPU; mobile handoff is explained rather than mislabelled as phone inference. Physical-device neural performance depends on memory and browser support.

The browser keeps each prepared recognizer or voice worker initialized briefly, consumes it on the next conversion rather than loading the same model twice, and releases idle workers after 150 seconds. This is an optimization, not a guaranteed phone latency. A fast whole-clip recognizer mode is available; it can trade accuracy for speed.

### Bidirectional duration lock
When enabled, the interactive duration lock now matches the input duration whether the generated speech is longer or shorter, using pitch-preserving time-scale modification (not cropping). Unreviewed ASR/TTS results that are substantially longer or shorter require transcript review. A reviewed 2.5x tempo change may be hard to understand; warnings explain the adjusted speaking rate and users can turn off the lock for natural pace. Direct conversion is the default; transcript review is optional except when automatic checks detect a mismatch. This timing edit is excluded from research benchmarks.


## Bounded browser model reuse

The browser now keeps a single initialized neural worker for repeated same-model work, evicts it before switching model/language, releases it after 150 seconds idle, and recovers from failures. No parallel ASR/TTS models are retained. Files still require first-use network transfer; repeated runs reuse an initialized model when possible and otherwise use the existing browser cache. The worker-session regression verifies reuse, maximum one resident worker, concurrency, preparation failure and idle release.

Actual desktop browser preview, 27 December 2026: the same generic reviewed Hindi phrase produced valid playable audio on two successive runs. Cold first-use download plus synthesis: 54.9 s, 1.881938 s output; immediate warm repeat: 4.2 s, 1.891438 s output. Both players had readyState 4. The difference includes first-use network transfer and initialization, not an isolated inference acceleration. No physical phone speed, speaker identity, or real-whisper recognition accuracy claim is implied.
