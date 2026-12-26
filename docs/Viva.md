# SwarAI viva practice

1. **What is SwarAI?**  
   A Hindi speech experiment that estimates voicing from whispered input.

2. **What causes whispered speech?**  
   Air turbulence produces sound with little regular vocal fold vibration.

3. **Why is gain insufficient?**  
   It scales existing samples and cannot reconstruct missing harmonics.

4. **What is F0?**  
   The repetition frequency of a periodic source, measured in hertz.

5. **Can you recover the exact original pitch?**  
   No. Multiple pitch contours can fit one whisper.

6. **What is a voiced frame?**  
   A short interval with evidence of periodic excitation.

7. **How is direct conversion different from ASR?**  
   The model maps acoustic frames without decoding text.

8. **What is the regeneration path?**  
   Hindi recognition produces text that a VITS model speaks.

9. **Why might regeneration change meaning?**  
   Recognition can substitute, insert or delete words.

10. **What does the DSP control do?**  
   It imposes artificial periodicity using the input spectral envelope.

11. **How many speech examples were supplied?**  
   None. The CSV contains 500 text prompts.

12. **What defines a pair?**  
   One speaker reads the same prompt in two speaking modes.

13. **Why collect consent?**  
   A voice can identify a participant and training creates derived data.

14. **What is a speaker-disjoint split?**  
   Every speaker belongs to exactly one partition.

15. **Can the same sentence occur in test and training?**  
   Yes for unseen-speaker testing. A new-text test must separate prompts too.

16. **Why start with a pilot?**  
   It exposes inconsistent reading, microphone placement and alignment problems.

17. **What is clipping?**  
   The signal exceeds the recording range and peaks flatten.

18. **What is DC offset?**  
   A nonzero signal mean. Subtracting the mean removes it.

19. **Why retain context around speech?**  
   Weak consonants can fall below the activity threshold.

20. **What is the sample rate?**  
   The input has 16,000 mono samples per second.

21. **Why does the vocoder use 22.05 kHz?**  
   Its training setup defines the output clock and Mel convention.

22. **Does upsampling recover missing high frequencies?**  
   No. It interpolates existing information.

23. **What is an STFT?**  
   A sequence of Fourier transforms over short overlapping windows.

24. **What is a Mel band?**  
   An auditory frequency range used to pool spectral energy.

25. **How long is a 160-sample hop?**  
   Ten milliseconds at 16 kHz.

26. **How long is a 400-sample window?**  
   Twenty-five milliseconds at 16 kHz.

27. **Why use logarithms?**  
   They compress the range of acoustic magnitudes.

28. **What does RMS measure?**  
   The root mean square amplitude of a frame.

29. **What is an MFCC?**  
   A cepstral coefficient obtained by transforming log-Mel features.

30. **Why use DTW?**  
   The two takes differ in speaking rate and pause placement.

31. **How can DTW fail?**  
   It can force unrelated sounds together after a reading error.

32. **Why use a CNN?**  
   Shared filters detect local spectral transitions.

33. **What does the BiLSTM add?**  
   Information from preceding and following frames.

34. **Why is it unsuitable for causal streaming?**  
   Its backward recurrence requires future audio.

35. **What does a Conformer combine?**  
   Local convolution and attention over longer context.

36. **Why freeze WavLM?**  
   It limits trainable parameters and permits feature caching.

37. **What is the risk of WavLM here?**  
   English pretraining may fail to distinguish Hindi sounds.

38. **Why use ECAPA?**  
   Its fixed-length representation offers speaker conditioning.

39. **What is the vocoder’s job?**  
   It synthesizes waveform samples from predicted acoustic features.

40. **Why use padding masks?**  
   Artificial frames should contribute no loss.

41. **Why compute pitch loss only on voiced frames?**  
   An unvoiced reference has no reliable F0 target.

42. **What is gradient accumulation?**  
   Adding gradients from several small batches before one update.

43. **What does early stopping monitor?**  
   Validation improvement, with a ten-epoch patience setting.

44. **How is WER calculated?**  
   Substitutions plus insertions plus deletions divided by reference words.

45. **What is voicing decision error?**  
   The fraction of aligned frames with mismatched voiced labels.

46. **Why report speaker cosine and listening judgments?**  
   A verification embedding can miss changes that people hear.

47. **What does real-time factor mean?**  
   Processing seconds divided by input seconds.

48. **Why leave PESQ and STOI empty?**  
   Separately spoken references lack sample-level synchronization.

49. **What evidence exists today?**  
   Signal, storage and HTTP tests on synthetic data. Hindi quality remains unmeasured.

50. **What should happen next?**  
   Collect a pilot, verify reference resynthesis, train the baseline and test unseen speakers.
