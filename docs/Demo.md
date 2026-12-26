# Five-minute demonstration

**0:00–0:45.** Say the same Hindi phrase normally and in a whisper. Explain the missing periodic source. Show the method selector and explain which models are installed.

**0:45–1:45.** Start preview.bat. With your own consent, record “आज मौसम बहुत अच्छा है।” Keep history off. Play the input. Select the DSP experiment and convert. Describe any buzz or lost sounds honestly. Download the generated file. If microphone access fails, use a permitted WAV. The synthetic noise sample checks plumbing only.

**1:45–2:30.** Open analysis. Inspect the Mel plot and periodic frames. Explain why an estimated pitch for the whisper is uncertain. Add your own normal reference for visual comparison.

**2:30–3:30.** In Dataset studio, read the consent wording. Demonstrate a normal take and a whisper with the same prompt. Show playback, retake and save. Export only when all participants authorize that destination. Use a clean demonstration database.

**3:30–4:30.** Show the notebook and speaker split. Explain the CNN, bidirectional context and pitch head. If an evaluated checkpoint is installed, demonstrate its actual output. If regeneration is available, compare the transcript with the intended words. Otherwise show the disabled method and state the missing prerequisite.

**4:30–5:00.** Open Performance. Separate software test results from unmeasured speech quality. Close by describing the held-out listening study. Delete demo recordings when requested.

## Easy Hinglish explanation

Whisper karte waqt awaaz mein regular vibration bahut kam hota hai. Volume badhane se wahi whisper tez sunai deta hai. SwarAI ka research goal hai ki model normal recording se seekhe ki kis sound par pitch deni chahiye.

CSV mein 500 sentences hain. Har speaker ko ek hi line pehle normal aur phir whisper mein bolni hai. Dono recordings ka time alag ho sakta hai. DTW milte-julte sounds ko align karta hai. CNN chhote sound patterns dekhta hai, BiLSTM pehle aur baad ke sounds se context leta hai. HiFi-GAN predicted Mel features ko audio banata hai.

Demo mein DSP ka matlab signal processing hai. Ye artificial pitch add karta hai. Hindi ASR-TTS mode words pehchaan kar doosri synthetic voice mein bolta hai. Asli deep learning comparison ke liye paired recordings, training aur naye speakers par testing abhi baaki hai.

## Résumé entry

Developed SwarAI, a React and Python prototype for paired Hindi speech collection and whisper reconstruction. Implemented consent-aware SQLite storage, audio analysis, DTW alignment and PyTorch training pipelines for recurrent and Conformer models. Verified the local signal-processing workflow with automated tests.
