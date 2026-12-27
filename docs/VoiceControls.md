# Transcript review and WAV controls

## Start here

Select **AI voice regeneration** and choose the language you spoke. Keep **Review words before generating** enabled. Record a short phrase or upload a clip, then select **Transcribe & review**. Correct names, numbers and missing words in the editor. Select **Generate reviewed text** to synthesize those edits directly. You can also type a script without uploading audio. Use **Transcribe again** to retry recognition and restore the previous draft if needed. **Preview initials in Hindi** shows how uppercase initials will sound before you apply the edit. For consistent Hindi speech, spell English words in Devanagari. Switching scripts can switch speakers.

- **Compact** is the default Hindi recognizer. **Adaptive** keeps the whole recording together first, then checks suspicious readings. **Fast** runs once. **Compare** makes a second reading with different preprocessing. When the readings differ, use **Swap readings** to work from either draft. Matching readings can still be wrong.
- **Hindi Small** is an optional 181 MiB download. Use **Prepare model** to check the selected recognizer and start its download, or transcribe directly. Uploading alone does not download weights unless auto-convert is enabled. The larger model uses more memory and can take minutes. Use **Cancel** to stop a browser conversion while keeping the source. The [quantized Hindi model](https://huggingface.co/Manish881/voicyos-whisper-hindi-small-ggml/tree/f476c92dde59ab1acf6eaa2d8df2d337c506abb5) derives from [vasista22/whisper-hindi-small](https://huggingface.co/vasista22/whisper-hindi-small). Consult the upstream model card and licence files. Weights download on demand.
- **Instant enhancement** bypasses transcription entirely. Use it when retaining the original words and timing matters most. The tonal component is synthetic.

## Tune a result

In **Conversion settings → Generated audio**, start with **Natural** at **1×**. Try **Warm** to soften brightness or **Clear** for more presence. **Bypass** restores the original generated master at normal speed. Tone and speaking speed reprocess that same master locally, so changing them repeatedly does not accumulate effects. The WAV download contains the current settings. The speed menu on an individual player is for temporary listening only. Local history stores the master before these edits.

Duration matching is optional. For regenerated speech, an extreme mismatch keeps the natural pace with a warning. No processing can guarantee exact speaker recovery.

## Trained methods

Choose **Laptop GPU methods** in settings. Desktop opens the selected method in the local workspace. Start it first and provide the recording there. The public website does not send audio to the laptop. For a phone using a private laptop, follow the [companion setup](MobileGPUCompanion.md) and select the same method. The separate companion uses its own basic output player. Browser tone controls are available in the main web app and the local React studio.

The three residual checkpoints use synthetic training pairs. They convert audio directly and do not produce transcript candidates. Check the actual device in the local workspace. A fresh research setup uses CPU unless a compatible GPU environment is already installed. Run setup.bat for the CUDA environment first on a supported Windows machine, then Setup-Research-Pilot.bat and Start-Research-Pilot.bat.

## Verification scope

The three published checkpoints produced non-silent 22.05 kHz mono audio through the CPU inference path with a synthetic Hindi test phrase and the pinned component weights. This verifies loading and waveform generation. It does not measure intelligibility or CUDA performance. Browser tests exercised Whisper recognition and Hindi TTS. Both Hindi recognizers made word errors on synthetic speech. The larger model also returned malformed characters in a test, so unsupported text now triggers review and must be corrected before synthesis. A real Hindi whisper accuracy comparison requires reference transcripts and consented recordings.

Run the Python tests and scripts/check_*.mjs on a compatible Node version. Rebuild the hosted assets from frontend with npm ci, npm run build:research and npx vite build --mode hosted, then rerun the hosted checks from the repository root. Vercel serves web/.
