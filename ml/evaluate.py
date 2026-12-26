"""Score actual generated audio on the frozen test partition. No simulated scores."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import librosa
from ml.audio import SR, clean, decode, wav, harmonic
from ml.features import ROOT,WEIGHTS,DEVICE,read_rows,align,speechbrain
from ml.predict import predict,recognize


def measure(x,y):
    def features(a):
        mel=librosa.feature.melspectrogram(y=a,sr=SR,n_fft=1024,win_length=400,hop_length=160,n_mels=80)
        db=librosa.power_to_db(mel)
        f0=librosa.pyin(a,sr=SR,fmin=65,fmax=450,frame_length=1024,hop_length=160)[0]
        cep=librosa.feature.mfcc(S=db,n_mfcc=25)[1:].T
        return torch.from_numpy(db.T),cep,np.nan_to_num(f0)
    a,c,p=features(x)
    b,d,q=features(y)
    ids=align(a,b).numpy()
    q=q[ids]
    common=(p>0)&(q>0)
    # Convert dB-power cepstra to natural-log magnitude before applying the MCD factor.
    mcd=np.mean(np.linalg.norm(c-d[ids],axis=1))*np.sqrt(2)/2
    return {'MFCC distortion (dB, DTW proxy)':float(mcd),
            'VDE':float(np.mean((p>0)!=(q>0))),
            'F0 RMSE (Hz)':float(np.mean((p[common]-q[common])**2)**.5) if common.any() else None}


def embedding(x):
    return speechbrain('ecapa').encode_batch(torch.from_numpy(x).to(DEVICE)[None]).flatten()


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['whisper','gain','dsp','baseline','conformer','proposed','regen'],default='baseline')
    parser.add_argument('--data',type=Path,default=ROOT/'dataset')
    parser.add_argument('--speaker',action='store_true')
    parser.add_argument('--asr',action='store_true')
    args=parser.parse_args()
    m=args.mode
    rows=[r for r in read_rows(args.data) if r['split']=='test']
    if not rows:
        raise ValueError('No held-out speakers')
    denoise=True
    if m in ('baseline','conformer','proposed'):
        state=torch.load(WEIGHTS/(m+'.pt'),weights_only=True,map_location='cpu')
        if state['signature']!=hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest():
            raise ValueError('Use the exact export used for training')
        denoise=state['config']['denoise']
        del state
    folder=ROOT/'results'/m
    folder.mkdir(parents=True,exist_ok=True)
    results=[]
    refs=[]
    transcripts=[]
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for r in rows:
        x,ref=[decode(Path(r[k]).read_bytes()) for k in ('whisper','normal')]
        start=time.perf_counter()
        if m=='whisper':
            y=x
        elif m=='gain':
            y=x*.9/np.max(abs(x))
        elif m=='dsp':
            y=harmonic(clean(x))
        else:
            y,rate,_=predict(clean(x,denoise),m)
            y=librosa.resample(y,orig_sr=rate,target_sr=SR)
        elapsed=time.perf_counter()-start
        metrics=measure(y,ref)
        metrics.update(seconds=elapsed,RTF=elapsed*SR/len(x))
        if args.speaker:
            metrics['Speaker cosine']=torch.cosine_similarity(embedding(y),embedding(ref),dim=0).item()
        if args.asr:
            refs.append(r['transcript'].strip())
            try:
                transcripts.append(recognize(y))
            except ValueError:
                transcripts.append('')
        results.append(metrics)
    summary={k:float(np.mean(v)) if (v:=[r[k] for r in results if r[k] is not None]) else None for k in results[0]}
    summary['Utterances']=len(results)
    summary['Speakers']=len(set(r['speaker'] for r in rows))
    if m in ('baseline','conformer','proposed'):
        summary['Evaluation']='held-out-speakers'
        with (WEIGHTS/(m+'.pt')).open('rb') as f:
            summary['Checkpoint SHA256']=hashlib.file_digest(f,'sha256').hexdigest()
        summary['Dataset SHA256']=hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest()
    if args.asr:
        from jiwer import wer,cer
        summary.update(WER=wer(refs,transcripts),CER=cer(refs,transcripts))
    if DEVICE=='cuda':
        summary['Peak CUDA MiB']=torch.cuda.max_memory_allocated()/2**20
    for key in ('WER','CER','Speaker cosine','PESQ','STOI','MOS'):
        summary.setdefault(key,None)
    print(summary)
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
