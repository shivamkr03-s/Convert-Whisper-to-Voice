# Direct model quality: validation-only ablation

The initial synthetic pilot's direct CNN-BiLSTM/Conformer/proposed outputs gave poor held-out ASR quality. To diagnose the bottleneck, run a deterministic ten-speaker subset from the **validation** split using the exact licensed synthetic-pair data. The original normal utterance is the upper reference; the oracle passes its ground-truth mel directly through the existing HiFi-GAN vocoder. No test-set tuning or real-whisper claim.

Dataset manifest SHA256: 410818a3a53407626e12cd05bf6b48eda87b4da22084073a4986f7df78fdb473. NVIDIA RTX 3050 CUDA inference, pinned components. ASR is the existing Hindi offline reference recognizer.

| Validation condition | WER | CER |
|---|---:|---:|
| Original normal speech | 14.86% | 5.78% |
| Pseudo-whisper gain-normalized | 37.16% | 21.16% |
| Oracle normal mel + HiFi-GAN | 16.89% | 6.49% |

The oracle is close to the normal reference (2.03 percentage points WER difference). This suggests the learned acoustic mapping, not only the vocoder, is the primary bottleneck in this pilot. Oracle performance is **not** the converter's accuracy.

Reproduction: python -m scripts.validate_vocoder_oracle DATA_DIRECTORY OUTPUT_JSON. No recordings or utterance transcripts are included in the report.

The optional residual mapper experiment starts from the source log-mel, with a zero-initialized bounded residual, instead of regressing all acoustic content from normalized features. Train/evaluate on synthetic data only: python -m scripts.research_residual --data DATA_DIRECTORY --mode conformer --epochs 6 --output PRIVATE_FRESH_EXPERIMENT_DIRECTORY. This experiment writes independent checkpoints and validation data; it never deploys or overwrites existing model weights. Publish the new validation metrics only after actual execution. Genuine paired Hindi whispers are still necessary.

## Residual Conformer exploratory validation (actual GPU training)

Six epochs on the 97 synthetic training pairs, with 32 synthetic validation pairs used for acoustic loss. ASR diagnostic uses the same fixed ten-speaker validation subset as the oracle. Incumbent direct Conformer: WER 104.05%, CER 89.56%; zero residual: WER 40.54%, CER 25.53%; trained epoch 3: WER 32.43%, CER 18.76%; trained epoch 6: WER 32.43%, CER 20.73%. WER may exceed 100% because of insertion errors. Selected epoch 3 by validation WER then CER, before the held-out test. These are not real-whisper results. Held-out test evaluation is separate: python -m scripts.evaluate_residual --data DATA --checkpoint EPOCH3_CHECKPOINT --split test --output PRIVATE_TEST_REPORT.

## Frozen held-out residual Conformer result (actual GPU inference)

The validation-selected epoch-3 checkpoint was evaluated once on the original 31 synthetic held-out utterances (13 unseen speakers). Dataset SHA256: 410818a3a53407626e12cd05bf6b48eda87b4da22084073a4986f7df78fdb473. Checkpoint SHA256: 158112db6afec40a8fd81350f99ba391e85672075fe14fe337250132a1401050. CUDA RTX 3050 evaluation.

| Method | WER | CER |
|---|---:|---:|
| Original Conformer pilot | 114.25% | 101.24% |
| Raw pseudo-whisper | 46.79% | 30.31% |
| Gain normalization | 44.66% | 23.83% |
| Residual Conformer epoch 3 | 40.38% | 20.78% |

The residual result improves the original direct Conformer and both simple baselines on this synthetic partition. It does not establish real Hindi whisper accuracy or speaker identity preservation. Speaker and acoustic metrics remain to be collected before offering an additional local experimental model.
Additional residual options are local-only and shown only after validated test improvement, with checkpoint-hash-matched finite WER, CER, and speaker similarity. Existing pilot checkpoints stay separate; real-whisper model gates remain false.
