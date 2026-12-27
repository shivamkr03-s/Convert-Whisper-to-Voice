# SwarAI release checks · 27 December 2026

## Scope

The baseline was 706b77c (production index-BHGews6O.js and index-CKuU5xrO.css). New training scripts and reports through 47a4cdc were retained. No private speech, candidate checkpoints or laptop endpoints were published. No new weights were promoted. See [voice controls](VoiceControls.md) for usage.

## Hindi ASR on an RTX 3050 Laptop GPU, 6 GB

The original pilot manifest beginning 410818a3 identifies the frozen pseudo-whisper test split. The same 31 synthetic clips from 13 speakers were decoded in order before and after. No GPU fallback occurred. Normalized WER and CER are proportions of word and character errors respectively. Lower is better.

| Local mode | WER | CER | Last word differed | Total seconds | Warm median seconds |
|---|---:|---:|---:|---:|---:|
| Adaptive before | 39.43% | 22.69% | 11 | 21.34 | 0.548 |
| Adaptive after | 38.95% | 22.18% | 9 | 19.65 | 0.610 |
| Fast before | 43.23% | 24.96% | 10 | 22.81 | 0.543 |
| Fast after | 42.99% | 24.81% | 10 | 24.02 | 0.589 |

There were no empty predictions. A final word mismatch can be a substitution. No review warning fired on these clips despite word errors. Keep manual review enabled. Fast ran first, with 2.158 s before and 1.428 s after for the cold first clip. Adaptive reused that model. The first Adaptive call took 0.284 and 0.270 s respectively. Peak allocated Torch memory across the new run was 822.85 MiB, excluding CTranslate2, browser and driver allocations. One run per version cannot establish a reliable speedup. Fast was unchanged and illustrates run-to-run variance.

Five candidate settings were screened on 32 validation clips. The selected CUDA Adaptive setting used a linear low-band coefficient of 2.0, 600 Hz and beam 5. Validation WER changed from 24.50% to 23.39% while CER worsened from 13.07% to 13.45%. The browser and CPU decoders were excluded from this tuning. These numbers do not estimate accuracy on genuine whispers. The historical [real English evaluation](ExternalRealWhisperBenchmark.md) is separate. No approved genuine Hindi references or owner problem recording were available.

## Waveforms and listening

- Local synthesis at 16 kHz produced 1.82475 s for “आज मौसम बहुत अच्छा है।” with peak 0.635 and zero WER and CER on this single ordinary TTS example. Natural, Warm and Clear were intelligible in a listening spot check. Mixed “मेरा कोड AI ५७ है।” was 2.4023 s with peak 0.765. The voice change made the A less clear. The optional “ए आई” spelling made the letters clearer. No controlled listener panel was run.
- All three verified synthetic residual pilots ran with actual weights on CUDA. CNN + BiLSTM, Conformer and WavLM + ECAPA + Conformer had peaks 0.677, 0.837 and 0.851 respectively at 22,050 Hz. Unmatched outputs lasted 2.4033 s. The local API with matching enabled produced 50,187 samples per method for a 2.27606 s input. No clipped samples appeared in these checks. Residual output still sounded metallic or whispery. Speaker identity and naturalness are unproven.
- Browser checks covered 375 px and desktop layouts, WAV upload, cancellation and retry, Instant, and a 2.49 s bilingual WAV using real browser voice weights. The compact Hindi download was cancelled at 53% after a stall. No completed browser ASR accuracy run. A simulated permission rejection and a Web Audio test tone exercised the real recorder, pause, resume and stop. The final Warm player and download shared one Blob URL. The downloaded 16-bit mono WAV contained 109,440 samples at 16 kHz (6.84 s), maximum absolute PCM 30,474 and zero clipped samples. With the local server stopped, a cached reload, Hindi initials preview, apply and restore, and 4.14 s Instant conversion succeeded.
- The offline fixture substituted only microphone input and permission. Network failure, cache corruption, session cancellation and stale job regressions use simulated inputs. Physical phones, real microphone capture, authenticated phone pairing, all codec/device combinations, separate CPU pilot execution and full English or Hindi Small browser recognition remain unverified.

## Reproduce

Run the following from the project root with the pinned local models and the original licensed synthetic split. Keep the output directory private and outside the repository.

~~~sh
python -m pytest -q
python -m scripts.verify_release --data <original-pilot> --out <private-directory>
python -m scripts.check_research_inference --data <original-pilot> --modes baseline_residual conformer_residual proposed_residual --output <private-report.json>
cd frontend
npx tsc --noEmit
npm run build:research
npx vite build --mode hosted
cd ..
for test in scripts/check_*.mjs; do node "$test" || exit 1; done
~~~

37 Python tests passed with two dependency deprecation warnings. All nine JavaScript regression scripts, TypeScript and both builds passed. The research bundler also reported non-fatal module directive warnings.
