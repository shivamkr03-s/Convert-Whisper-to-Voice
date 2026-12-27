"""Oracle vocoder ablation on the frozen validation split, not the test split."""
import json, hashlib, sys, time
from pathlib import Path
import numpy as np
import torch, torchaudio
from jiwer import wer,cer
from ml.audio import decode,clean
from ml.features import read_rows,target,speechbrain,DEVICE,RATE
from ml.predict import recognize
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
rows=[r for r in read_rows(root,synthetic=True) if r['split']=='validation']
# Deterministic first utterance per speaker, up to 10 speakers; never use held-out test for tuning.
sel=[];seen=set()
for r in rows:
    if r['speaker'] not in seen:
        seen.add(r['speaker']);sel.append(r)
    if len(sel)==10:break
refs=[];raws=[];oracles=[];gains=[];seconds=[]
def asr(x):
    try:return recognize(x)
    except ValueError:return ''
with torch.inference_mode():
    model=speechbrain('hifigan')
    for i,r in enumerate(sel):
        normal=clean(decode(Path(r['normal']).read_bytes()),False)
        whisper=clean(decode(Path(r['whisper']).read_bytes()),False)
        mel,_=target(normal)
        start=time.perf_counter()
        y=model.decode_batch(mel.T[None].to(DEVICE)).flatten().cpu()
        y=torchaudio.functional.resample(y,RATE,16000).numpy()
        y=y/max(1.,abs(y).max())
        refs.append(r['transcript'].strip())
        raws.append(asr(normal))
        gains.append(asr(whisper))
        oracles.append(asr(y))
        seconds.append(time.perf_counter()-start)
        print(f'{i+1}/{len(sel)} validation oracle completed',flush=True)
report={'purpose':'synthetic validation vocoder oracle diagnostic; not final test metrics','device':DEVICE,'utterances':len(sel),'speakers':len(seen),'manifest_sha256':hashlib.sha256((root/'metadata.csv').read_bytes()).hexdigest(),'reference_normal':{'WER':wer(refs,raws),'CER':cer(refs,raws)},'pseudo_whisper_gain':{'WER':wer(refs,gains),'CER':cer(refs,gains)},'oracle_normal_mel_hifigan':{'WER':wer(refs,oracles),'CER':cer(refs,oracles)},'mean_seconds':float(np.mean(seconds))}
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
