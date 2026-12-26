# Literature survey and dataset audit

## Research question

Can explicit pitch and voicing supervision improve intelligibility for unseen Hindi speakers when only a small paired corpus is available? The papers below motivate the experiment. Each limitation is an implication for SwarAI. Results from the source papers are external evidence.

| Study | Method | Data and evaluation | Gap and design decision |
|---|---|---|---|
| [1] M. Patel et al. (2019) | Inception branches map whisper spectra at multiple scales. | wTIMIT, objective comparisons and listening tests. | Speaker-specific evaluation motivates a separate unseen-speaker split. |
| [2] K. R. Gupta et al. (2024) | Masked cycle-consistent translation combines VAD and spectrogram mapping. | wTIMIT US subset, PESQ, generator loss and MOS. | The mask and VAD depend on the corpus. Check weak Hindi consonants after trimming. |
| [3] J. Rekimoto (2023) | A shared unit encoder separates speech content from waveform reconstruction. | LibriSpeech and wTIMIT, WER, CER, BLEU and MOS. | English unit transfer leaves Hindi pronunciation uncertain. Test an encoder ablation. |
| [4] F. Ritter-Gutierrez et al. (2026) | Conditional flow matching uses synthetic aligned pairs and ASR features. | CHAINS and wTIMIT, WER, listening tests and F0 contours. | Synthetic training can miss real recording conditions. Reserve real whispers for testing. |
| [5] D. Liu et al. (2026) | Soft-DTW, a Conformer VAE and a separate generator reduce reliance on paired data. | AISHELL6-Whisper, DNSMOS, UTMOS, CER and speaker similarity. | Chinese evidence does not measure Hindi transfer. Compare against simple DTW first. |
| [6] Z. Fang et al. (2026) | Bidirectional generation supplies pseudo-pairs from normal recordings. | Chinese and English pairs plus wTIMIT experiments, WER, CER, similarity and F0 correlation. | Synthetic pairs need provenance tags and a real-only test set. |
| [7] A. Gulati et al. (2020) | Attention models long context while convolutions model local transitions. | LibriSpeech, word error rate. | ASR performance does not establish reconstruction quality. Compare against the same decoder with recurrence. |
| [8] S. Chen et al. (2021) | Masked prediction and denoising provide reusable speech features. | Libri-Light, GigaSpeech and VoxPopuli, SUPERB task scores. | The selected model targets English. Measure Hindi transfer and code-mixed errors. |
| [9] B. Desplanques, J. Thienpondt and K. Demuynck (2020) | Channel attention and attentive pooling compress speaker information. | VoxCeleb verification, equal error rate and detection cost. | Whisper embeddings may drift. Check human identity judgments independently. |
| [10] J. Kong, J. Kim and J. Bae (2020) | Periodic discriminators support efficient Mel inversion. | LJSpeech and unseen-speaker synthesis, MOS and synthesis speed. | An English single-speaker vocoder may alter timbre. Test normal Mel resynthesis before evaluating the mapper. |

## Corpus screening

A paired example requires the same speaker and utterance in both styles. No verified, downloadable Hindi pair collection with unambiguous usage permission was established in this review. This does not establish that none exists. No external corpus is bundled. Unknown fields require checking with the publisher before reuse.

| Source and access | Coverage | Rights and decision |
|---|---|---|
| [wTIMIT as described in Gupta et al.](https://arxiv.org/pdf/2408.14797), Table 2 | English, predominantly parallel. Their 24-speaker subset used 15 h 31 min normal and 16 h 25 min whispered training speech. These figures describe the study subset. | Current distribution, recording rate and license unconfirmed. Do not confuse with LDC wideband telephone TIMIT. |
| [CHAINS, University College Dublin](https://chains.ucd.ie/docs/chains_corpus_specom2006.pdf) | Approximately 36 speakers, English, 44.1 kHz, multiple styles including whispers. Check sentence overlap by speaker. | Contact the corpus maintainers for research access. Total duration and redistribution rights unverified. |
| [Wspire, IISc](https://spire.ee.iisc.ac.in/src/wspire.php) | 88 speakers, five devices, 44.1 kHz downsampled to 16 kHz, neutral and whispered pairs. | Use the institutional Download link. Hindi content, duration and license were not established, so no automatic import. |
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | 22 languages including Hindi. The card describes about 23.7k hours and 51k speakers across languages. | CC BY 4.0 per card. Follow repository access requirements. Check subset counts and rate locally. No verified whisper pairing. |
| [Common Voice](https://commonvoice.mozilla.org/bfd/datasets) | Hindi scripted speech, release 27.0 listed as MP3. Counts, duration and rate depend on release. | Find the Hindi version on Mozilla Data Collective. CC0 listing. No paired mode assumed. |
| [OpenSLR 118](https://www.openslr.org/118/) | Gram Vaani Hindi, 100 h transcribed training, 5 h development, 3 h evaluation plus other archives. Rate and speaker count unverified here. | Academic use allowed by the publisher. Obtain permission for commercial use. Select archives from the listed mirrors. No verified whisper labels. |
| Local pilot | 500 distinct text prompts in six categories. 16 kHz mono after processing. No recordings supplied. | Individual local consent, separate export and cloud permission. Speaker IDs and sentence IDs join the two takes. |

## Model selection and access

* [Faster-Whisper base](https://huggingface.co/Systran/faster-whisper-base) is multilingual, MIT per card. The baseline forces Hindi decoding and CPU int8. It can hallucinate or miss quiet consonants.
* [MMS Hindi](https://huggingface.co/facebook/mms-tts-hin) uses VITS with a Hindi tokenizer and a CC BY-NC 4.0 license. Use for authorized noncommercial experiments. Code switching and names require review.
* [WavLM Base Plus](https://huggingface.co/microsoft/wavlm-base-plus) exposes 768-dimensional contextual features. Its card warns of English specialization and links the [upstream license](https://github.com/microsoft/UniSpeech/blob/main/LICENSE). Confirm terms before redistribution. Compare multilingual XLS-R or IndicWav2Vec in future work.
* [ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) and [HiFi-GAN](https://huggingface.co/speechbrain/tts-hifigan-ljspeech) carry Apache 2.0 model cards. The former accepts mono 16 kHz audio. The latter expects 80 Slaney log magnitude bands at 22.05 kHz, 1024 Fourier points and 256 samples per hop with 8 kHz upper frequency. The code calls the published feature helper. Neither model has an established Hindi whisper score here.

## IEEE-style references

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
