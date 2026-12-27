# Real Hindi whisper research validation protocol (pending data)

## Data availability audit

As of 27 December 2026, no downloadable Hindi corpus with verified same-speaker/same-sentence normal and whisper pairing and compatible reuse rights has been identified. The [CLARIS paper](https://vineet-gandhi.github.io/assets/pdf/Whisper_to_Speech_CHI_2026.pdf) reports 10 Hindi whisper speakers and about 8.9 hours of whispered audio; the [project page](https://claris-w2s.github.io/CLARIS/) shows demonstration examples. That is not an authorized paired normal/whisper corpus download. The [IISc SPIRE dataset catalogue](https://spiredatasets.ee.iisc.ac.in/) identifies its paired corpus as Indian English. [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) is normal-speech source data for the synthetic pilot only. Do not treat the Whisper ASR model name as evidence of true whispered audio or scrape demo audio. If the CLARIS authors can share genuinely paired Hindi data with consent and a research license, obtain written permission and inspect schema before import.

## Stage 1: functional real-data intake

Use the existing Dataset Studio on the local workspace at http://127.0.0.1:8000. At least three consenting adult Hindi speakers, each recording 20 identical prompts in normal voice and natural whisper, yields 60 pairs, 120 recordings. This is a *pipeline pilot*, not a publishable effectiveness study. Whisper means no deliberate vocal-fold vibration, not merely quiet voiced speech. Record in a comfortable style with short breaks. Keep microphone distance and recording environment comparable. Do not collect personal names or contact details in audio.

Explain purpose, local storage, optional model training, any future sharing, retention, withdrawal deadline, and speaker anonymity before obtaining explicit consent. Participation and withdrawal must be voluntary. Obtain supervisor / institutional ethics approval where required before recruiting or publishing results. Do not record people without consent. Use pseudonymous speaker IDs consistently and retain consent records separately; raw audio, transcript manifests and identifiers stay private. No public voice recording upload.

Use the existing 500 prompts. Listen to both renditions, reject clipping, background talk, mismatched words, missing words or voiced takes mislabeled as whisper. Resample mono to 16 kHz, keep the original private files; document rejection reasons. Use **Private training export** in local Dataset Studio (or the hosted browser private pairs JSON) to obtain a compatible single complete JSON. Preserve a local private copy outside synced folders. For the automatic intake, use the explicitly opted-in local private research inbox at ~/.swarai/research/inbox (outside the source checkout). The importer refuses outputs inside OneDrive, common synced folders or the project checkout. Copy only consented Dataset Studio exports into that inbox; do not scan Downloads. Use check-only first. Use the split at speaker level; do not split random utterances from the same person across train and test.

## Stage 2: thesis evaluation design

A proposed starting target is 30 adult speakers, 50 pairs each (1,500 pairs, 3,000 recordings), covering multiple Hindi dialects, accents, genders, mic devices and noise conditions without recording sensitive information. At a mean five seconds per take this is around 4.17 hours total, 2.08 hours per style. This is a plan, not collected data or a guaranteed adequate sample size. Determine final sample size with your supervisor from validation variability and feasibility.

Pre-specify a frozen speaker-disjoint split, e.g. train 24, validation 3, test 3, with minimum three speakers per evaluation split; prefer more held-out speakers for reliable confidence intervals. Keep a speaker-disjoint development set for all tuning and publish the partition rule and salted manifest digest, not speaker identities. The existing auto-export approximates 80/10/10; verify actual counts and do not reassign splits after seeing test results.

### Evaluation

- Compare raw whisper, gain normalization, DSP, ASR/TTS, CNN-BiLSTM, Conformer and proposed model. Preserve a natural recorded reference.
- Train and choose checkpoints only on training/validation. Freeze the chosen model and ASR reference; run each method once on the same real test corpus.
- Report strict WER/CER, speaker cosine (proxy only), duration deviation, voicing decision error, jointly voiced F0 RMSE and real-time factor. No hallucinated MOS/PESQ/STOI. Separate latency by hardware.
- Add blinded and randomized listening with consenting adult raters. Rate naturalness and intelligibility on a predeclared 1–5 scale; ask speaker similarity only when raters have an authorized normal reference. Preserve anonymized rater IDs and randomization seed. Report count, agreement and speaker-clustered bootstrap confidence intervals. Never substitute an automated score for human MOS.
- Report failure cases and sample sizes, dialect/device stratification where sample size supports it. Test-domain metrics are currently **not measured**.
- Release only aggregate results and authorized checkpoint metadata; never publish raw recordings without separate explicit permission.


## Isolated private training and explicit local activation

The automatic intake places each genuine run into ~/.swarai/research/runs/<manifest digest>/{pairs,weights,results}. Unrelated public pretrained components and synthetic checkpoints remain in the existing project. The source checkout is not used to hold raw real pairs, feature caches, real model weights, or private training reports. This prevents automatic synchronization of private recordings and weights with a OneDrive-hosted checkout. Review existing consent terms and dataset provenance before importing. Real model options stay disabled by default; after an independently reviewed real held-out evaluation, the local API may be deliberately started with SWAR_ENABLE_REAL_MODELS=1, SWAR_REAL_WEIGHTS pointing to the approved private run weights folder, and SWAR_REAL_RESULTS pointing to that run results folder. No automatic public release or cloud GPU endpoint is configured.
