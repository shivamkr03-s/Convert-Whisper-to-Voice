# Expanded synthetic Hindi dataset and Conformer evaluation (27 Dec 2026)

The original 160 licensed Hindi normal-speech/pseudo-whisper pairs were preserved. We generated 240 additional training-only pairs from the pinned SPRINGLab IndicVoices-R Hindi release, CC BY 4.0, derived from AI4Bharat IndicVoices-R. New whispered inputs are noise-excited LPC simulations with small spectral, gain and mic-noise variation. This is **not genuine human whispered Hindi**.

| Partition | Pairs | Source speakers |
|---|---:|---:|
| Train | 337 | 128 |
| Validation, frozen | 32 | 13 |
| Test, frozen | 31 | 13 |
| Total | 400 | 154 |

The original held-out metadata and audio bytes were independently checked unchanged; added training speakers cannot overlap with the validation or test speakers. Corpus normal-speech duration: 0.583 hours. The data audit checked 800 unique audio files, paired duration and format. Source revision: 8f9913669e3505acd38b97fa38bd027f49afeeef. Dataset manifest SHA-256: 995afc9759e93d5fc4499c10df801e5e9798022c36090c3abb9dd21d9eff6748.

The previous selected residual Conformer was warm-started on the expanded split, NVIDIA RTX 3050 6GB, three epochs. Selection used only ten frozen validation speakers, word error then character error, and included the incumbent.

| Validation | WER | CER |
|---|---:|---:|
| Incumbent | 32.43% | 18.76% |
| Epoch 1 | 37.16% | 22.57% |
| Epoch 2 | 32.43% | 16.64% |
| Epoch 3 (selected) | 31.76% | 16.93% |

The selected epoch was tested once on the same 31 held-out simulated whispers from 13 speakers:

| Held-out diagnostic | Existing Conformer | Expanded candidate |
|---|---:|---:|
| WER (lower better) | **40.38%** | 42.28% |
| CER (lower better) | **20.78%** | 23.32% |
| Speaker cosine (higher better) | 0.3203 | **0.3494** |
| F0 RMSE (Hz, lower better) | 121.04 | **120.00** |
| MFCC distortion proxy (lower better) | 44.05 | **38.33** |
| Local RTF | 0.071 | 0.096 |

The extra training improved several acoustic measures but **worsened held-out word recognition**. Accordingly, the candidate remains a private experimental checkpoint and has not replaced the current Conformer. The web browser's ASR is a separate recognizer; this experiment does not change browser transcript accuracy. Genuine Hindi paired recordings and human quality assessment are still needed.

Reproduction entry points: scripts/expand_synthetic_hindi.py, scripts/train_expanded_residual.py and scripts/run_expanded_pilot.py. The original data, candidate weights and actual transcripts are not published. Source: https://huggingface.co/datasets/SPRINGLab/IndicVoices-R_Hindi and https://huggingface.co/datasets/ai4bharat/indicvoices_r, licensed under https://creativecommons.org/licenses/by/4.0/.
