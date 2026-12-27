# Hindi recognition decoder selection (27 December 2026)

This is a local RTX 3050 experiment on licensed synthetic Hindi pseudo-whispers, not genuine whispered Hindi. The candidate used the existing Collabora Hindi-small CTranslate2 model, unchanged weights. We selected settings on 32 frozen validation samples and then compared only the incumbent and the selected setting on the 31 held-out test samples. Text was NFC-normalized, lowercased and stripped of punctuation consistently before WER/CER calculation. Timings are warm GPU recognition totals, not full conversion or mobile timings.

| Validation setting | WER | CER | Seconds |
| --- | ---: | ---: | ---: |
| Existing whole-clip beam 8 | 28.29% | 15.14% | 19.47 |
| Beam 8, no timestamp generation | 28.73% | 15.56% | 20.33 |
| Beam 8, no timestamps, mild presence band | 28.06% | 15.14% | 20.94 |
| Beam 8, no timestamps, gentle low-frequency tilt | **24.50%** | **13.07%** | 19.94 |
| Greedy, no timestamps | 29.84% | 16.92% | 18.38 |

| Held-out test only | WER | CER | Seconds |
| --- | ---: | ---: | ---: |
| Existing | 42.76% | 24.50% | 17.34 |
| Validation-selected tilt + no timestamps | 39.43% | 23.05% | 23.16 |

The selected adaptive local GPU recognition mode reduces WER by 3.33 percentage points (7.78% relative) compared with the incumbent under this scoring protocol, with an additional 5.82 seconds aggregate on 31 clips (about 0.19 seconds/clip). Fast local mode remains unchanged. This is a recognition improvement only: it does not demonstrate natural voice quality or real Hindi word accuracy. The browser WASM recognizer is a separate model/runtime and does not support the same timestamp flag through its current binding. Do not extrapolate the improvement to phones.

Reproduce with scripts/compare_asr_decode.py and the local licensed synthetic dataset. No voice recordings, private transcripts, or model weights are committed here.
