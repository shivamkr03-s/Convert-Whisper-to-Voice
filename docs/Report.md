# Hindi Whisper-to-Normal Speech Conversion Using Deep Learning
**SwarAI · B.Tech CSE (Data Science) · Shivam Kumar**

## Abstract

A whisper preserves much of the vocal tract articulation of speech while losing regular vocal fold excitation. A gain adjustment therefore leaves the problem of voicing unresolved. SwarAI investigates whether paired Hindi utterances can supervise a mapping to normal acoustic features. The implementation includes a collection tool, a recurrent baseline, two Conformer variants and separate Hindi text regeneration. The available input consists of 500 distinct prompts. Signal processing and data handling were tested with synthetic fixtures. No trained Hindi mapper or human evaluation was available, so the study reports engineering verification and specifies the remaining experiment.

## 1. Introduction and problem statement

A listener may hear a whispered sentence in a quiet room and miss the same words across a noisy channel. Two parts of the speech signal matter. The spectral envelope carries clues to vowel shape and articulation. A regularly vibrating source contributes harmonics and fundamental frequency, or F0. During whispering, turbulent airflow replaces much of that periodic source. Several voiced interpretations can explain the same whisper. The objective is to estimate plausible voicing while keeping the words, speaker characteristics and timing as stable as possible.

For example, “आज मौसम बहुत अच्छा है।” should retain its pronunciation and word order. A recognizer that substitutes a word can produce a fluent but incorrect synthesized sentence. Conversely, an acoustic model could preserve timing but introduce a metallic buzz. These failures motivate distinct tests for pronunciation, voice identity and naturalness.

## 2. Objectives, scope and prior work

The study compares direct acoustic mapping with simple controls and a transcription-based alternative. Its scope is short Hindi phrases from consenting participants on one trusted computer. The system cannot establish a speaker’s true pitch, diagnose a condition, guarantee anonymity or provide clinical treatment.

The [literature survey](Research.md) reviews work on spectrogram translation [1, 2], shared speech units [3], alignment and augmentation [4–6], contextual encoders [7, 8], speaker verification [9] and waveform synthesis [10]. Prior results span different languages, corpora and evaluation rules. Comparing their published scores directly would confound the effect of language, speaker overlap and vocoder choice. The gap addressed here is a controlled, low-resource Hindi experiment with explicitly separated speakers and the same normal-speech feature representation for each mapper.

## 3. System and implementation

The [architecture drawings](Architecture.md) describe the web client, server, inference queue and data store. A browser captures speech with MediaRecorder or loads a file. An offline audio context mixes it to mono and resamples it. FastAPI validates JSON, passes work to an inference thread and returns a random job ID. The client polls for status and plays a WAV. A separate lightweight server reuses the service layer without the deep learning packages. It supports the collection workflow when only NumPy is installed.

The database stores a speaker ID with a consent time, sentences with IDs, pairs with the recording condition and per-take paths, duration and digest. A unique pair key prevents a second entry for the same speaker and prompt. Each participant should use only one ID. History is optional and independent of the research corpus. Results, checkpoint files and training logs live outside SQLite. This design keeps large waveforms away from database rows but requires coordinated backup and deletion.

## 4. Data and preprocessing

The provided list contains 50 pilot prompts and 90 each in time, objects, conversation, study and travel. This is prompt coverage, not observed speech diversity. Review the pilot manually for aspiration, dental and retroflex stops, nasalization and code switching. Log omissions before expanding to more accents or speaking styles. A collection target of 20 speakers reading 50 prompts each would yield 1,000 pairs if every take passed. Actual counts come only from the exported metadata.

The server rejects empty clips, gross silence, excessive clipping, duplicate audio and pairs outside a duration ratio of 0.4–2.5. It cannot verify the spoken words. A second listener should flag omissions, reversed modes and background talk. Sort random speaker IDs once and allocate about 10% each to validation and test with a minimum of one speaker per reserved split when three or more people participate. Freeze the resulting manifest. Prompt overlap is allowed for testing speaker generalization. A separate unseen-text study must withhold prompt IDs too.

Remove DC offset and locate frames above a relative RMS threshold. Keep 140 ms of context on either side where possible. A frequency-dependent attenuation uses a low percentile noise estimate with a gain floor of 0.55. Weak fricatives are at risk, so retain a preprocessing ablation. Normalize the waveform and compute 80 input Mel bands with FFT size 1024, window 400 and hop 160 samples. Standardize each input channel over time. Resize to the decoder frame rate. The 22.05 kHz target represents an upsampled 16 kHz recording and cannot recover content above 8 kHz.

## 5. Mathematical formulation and algorithm

Let X and Y be whispered and normal feature sequences with different lengths. Compute cepstral vectors excluding the energy term. For frame distance d(i,j), dynamic time warping accumulates

$$D(i,j)=d(i,j)+\min\{D(i-1,j),D(i,j-1),D(i-1,j-1)\}.$$

A minimum-cost monotone path assigns each whisper frame one or more normal indices. The nearest integer to the mean matching index selects the target Mel frame and its pYIN pitch label. This preserves the whisper clock. Misread words can still yield a path, so alignment cannot replace listening review.

The baseline uses two convolutions, normalization, ReLU, dropout and two bidirectional LSTM layers. The Conformer uses sinusoidal position information, four attention heads and three convolution-augmented blocks. The proposed variant adds frozen WavLM content vectors and a 192-dimensional ECAPA summary from the input. A learned gain and offset condition hidden states on that summary. No second speaker recording is required.

The network predicts a log-frequency offset p and a voicing logit z. The decoder receives the hidden state, sigmoid(z) and p multiplied by sigmoid(z). With V the valid frames and U the voiced subset from the normal recording, the objective is

$$L=L_{Mel}+0.25L_{\Delta}+0.5L_{F0}+0.2L_{VUV}.$$

Mel L1 measures absolute log-spectrum error on V. The delta term penalizes changes in adjacent frames, excluding padded transitions. F0 loss is mean absolute error against log(F0/150) on U, with zero contribution if U is empty. Binary cross entropy on V penalizes voicing mistakes. When pitch is disabled both auxiliary losses drop out. The fixed HiFi-GAN generator inverts the Mel output after mapping. Training does not update that generator, so waveform adversarial and STFT losses are excluded.

## 6. Experimental design

Use a CPU development machine or the detected RTX 3050 Laptop GPU with 6 GB of memory. Training targets Python 3.11 and paired PyTorch and Torchaudio 2.6 builds. Colab is an option with separate participant permission. AdamW begins at 0.0001 with gradient norm clipped to one. The standard batch is four with two accumulation steps. Small GPU mode uses one item with eight steps. Validation loss selects the best checkpoint. After ten epochs without improvement stop early, up to 100 epochs. Record random seeds, exact package versions, model revisions and manifest hash.

For each trained architecture run the same held-out speakers. Compare the proposed system against separate runs disabling pitch, speaker conditioning, WavLM or denoising in the config. Archive each run before starting another. For an encoder-free comparison without speaker conditioning, train the plain Conformer. Report a per-speaker breakdown and confidence intervals from resampling speakers before drawing conclusions.

| Condition | What the comparison tests | Hindi outcome |
|---|---|---|
| Whisper and gain-only whisper | Audibility control | Not evaluated |
| Harmonic DSP | Artificial periodic excitation | Not evaluated |
| CNN-BiLSTM | Local spectral and recurrent context | Not evaluated |
| Conformer | Longer context | Not evaluated |
| WavLM, ECAPA and Conformer | Transfer and speaker conditioning | Not evaluated |
| ASR and MMS-TTS | Intelligibility after transcription | Not evaluated |
| Normal recording | Listener reference | Not evaluated |

## 7. Measurements and discussion

The waveform shows timing and clipping. STFT magnitude describes frequency content over time. A log-Mel plot emphasizes perceptually useful regions. MFCCs compress the envelope for alignment. Centroid and bandwidth describe spectral brightness and spread. Zero crossings indicate rapid sign changes and RMS shows energy. Autocorrelation gives a rough periodicity measure. Low periodicity can also indicate noise. Treat zero F0 in the display as missing. Formants would describe resonances but reliable tracking is outside this implementation.

The evaluator derives a DTW-aligned MFCC distortion proxy excluding coefficient zero. This is not standardized MCD. Pitch RMSE uses jointly voiced frames only and can conceal missed voicing. Report voicing decision error beside it. WER and CER compare the output recognizer with human-checked text. The current strict text comparison includes punctuation and can penalize harmless spelling differences. ECAPA cosine may favor the same embedding family used in training. Check it against independent listeners. The measured real-time factor divides processing seconds by input duration. Cold loading affects the first item. GPU allocation excludes other processes and CPU memory.

Independent takes differ in timing, so the evaluator leaves PESQ and STOI unset. Use them only with sample-synchronous references and compatible implementations. For a listening study randomize and blind the method, equalize playback loudness and obtain 1–5 ratings for naturalness, clarity, pronunciation, speaker similarity, noise and overall quality. Present a separate reference for identity. Collect a verbatim transcript before revealing the prompt. Report the number of participants, missing answers and uncertainty. No listening scores have been collected.

Eight lightweight service tests passed. An HTTP smoke test returned a decodable output from a two-second synthetic input. These results establish data flow, not speech naturalness. No inference accuracy, efficiency advantage or superiority among neural systems can be inferred.

## 8. Applications, limits and conclusion

Potential uses include a private classroom demonstration, speech technology research and accessibility prototyping with willing participants. The modular interface separates collection and evaluation from trained weights. Principal risks are speaker impersonation, unintended storage, transcription substitutions and performance gaps across accents. Mark outputs as synthetic. Honor withdrawal in exported copies and derived caches as well as local files. Retraining may be necessary after withdrawal.

A bidirectional encoder depends on future frames. Automatic conversion after a completed utterance cannot establish interactive streaming latency. Future work should test a causal encoder, chunk overlap, waveform continuity, multilingual encoders, Hindi vocoder adaptation and quantization. Before those extensions the decisive experiment is a held-out Hindi listening comparison. The current project provides the collection and experiment infrastructure for that study.

## References

[1] M. Patel et al., “[Novel Inception-GAN for Whispered-to-Normal Speech Conversion](https://www.isca-archive.org/ssw_2019/patel19_ssw.html),” SSW, 2019.

[2] K. R. Gupta et al., “[MaskCycleGAN-based Whisper to Normal Speech Conversion](https://arxiv.org/abs/2408.14797),” arXiv, 2024.

[3] J. Rekimoto, “[WESPER: Zero-shot and Realtime Whisper to Normal Voice Conversion for Whisper-based Speech Interactions](https://arxiv.org/abs/2303.01639),” CHI, 2023.

[4] F. Ritter-Gutierrez et al., “[FlowW2N: Whispered-to-Normal Speech Conversion via Flow-Matching](https://arxiv.org/abs/2603.04296),” arXiv preprint, 2026.

[5] D. Liu et al., “[WhisperVC: Decoupled Cross-Domain Alignment and Speech Generation for Low-Resource Whisper-to-Normal Conversion](https://www.isca-archive.org/interspeech_2026/liu26o_interspeech.html),” Interspeech, 2026.

[6] Z. Fang et al., “[WhispEar: A Bidirectional Framework for Scaling Whispered Speech Conversion via Pseudo-Parallel Whisper Generation](https://www.isca-archive.org/interspeech_2026/fang26b_interspeech.html),” Interspeech, 2026.

[7] A. Gulati et al., “[Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100),” Interspeech, 2020.

[8] S. Chen et al., “[WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900),” arXiv, 2021.

[9] B. Desplanques, J. Thienpondt and K. Demuynck, “[ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification](https://arxiv.org/abs/2005.07143),” Interspeech, 2020.

[10] J. Kong, J. Kim and J. Bae, “[HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646),” NeurIPS, 2020.
