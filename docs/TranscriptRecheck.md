# Hindi transcript recheck · 27 December 2026

In the browser, use **Transcribe & review**, then **Recheck words**. This runs one more full pass with a different start context and keeps the current editor contents. Listen before applying any highlighted differences. Tap a change to accept it individually, or edit the text directly. **Restore previous text** reverses the most recent accepted change. Use **Generate from transcript** for your reviewed words.

After changing language, recognizer or recognition mode, **Transcribe with new settings** runs recognition on the same clip. The previous draft stays available after a successful replacement. Changing settings alone does not trigger model downloads. **Compare** still supports two readings in a single request. Neither agreement nor disagreement is a confidence score.

## What was checked

The preceding app could reuse the previous transcript for synthesis after switching recognition settings. A normal retry could run the same decoding path again. Also, 16 kHz mono WAVs were going through the device audio sample rate and back to 16 kHz. The browser now decodes directly at 16 kHz and uses signed PCM rounding. Clipping, silence and duration checks remain in place.

On the same licensed synthetic validation WAV iv-r-000001 in the studio with Compact Hindi and Adaptive, the old audio preparation gave two word edits over 15 reference words. Direct-rate preparation gave one. The difficult word still differed from the reference. This is a single reproduction, not an overall accuracy estimate.

The paired diagnostic below used the actual hash-verified 78 MiB Hindi Q8 file and the bundled Whisper WASM service with two threads on decoded mono samples. For each split, the first three distinct speakers were selected as in [Compact Hindi conditioning](CompactHindiConditioning.md). Scores are NFC-normalized edit counts over the references, with punctuation removed and spaces included for character edits. Both passes retain the input. Recheck adds at most 240 ms of context within the 30 s limit.

| Synthetic split | First word edits | Recheck word edits | First character edits | Recheck character edits |
|---|---:|---:|---:|---:|
| Validation | 13/41 | 18/41 | 38/210 | 45/210 |
| Held-out | 8/22 | 6/22 | 24/101 | 17/101 |

A separate CUDA screening run on the full-precision Collabora Hindi base checkpoint with autocast and greedy decoding found validation WER 35.19% vs 32.07% with context on 32 clips. On 31 held-out clips WER worsened from 54.16% to 57.72%. This screening decoder is distinct from both the browser and the laptop small model. Keep the first reading and require explicit choice. These results do not establish lower error on genuine whispered Hindi, unfamiliar names or a physical phone.

The review flow was exercised using a locally cached model and synthetic WAV fixture, including preserving an edit, replacing one highlighted word, undo and changing recognition settings. Automated checks include onset and tail coverage, blank markers, adjacent corrections, repeats, negations, digits and a full 30-second retry. No new model weights or recordings are included.
