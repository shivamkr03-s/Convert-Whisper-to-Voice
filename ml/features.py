import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from ml.audio import SR,decode,clean

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=Path(os.getenv('SWAR_MODELS',ROOT/'models')).resolve()
DEVICE='cuda' if torch.cuda.is_available() and os.getenv('SWAR_DEVICE')!='cpu' else 'cpu'
RATE=22050
HOP=256


@lru_cache(maxsize=2)
def speechbrain(name):
    from speechbrain.inference.vocoders import HIFIGAN
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    cls=HIFIGAN if name=='hifigan' else EncoderClassifier
    path=WEIGHTS/name
    if not (path/'.ready').exists():
        raise ValueError(f'Run python -m scripts.download {name}')
    # SpeechBrain's ECAPA YAML otherwise resolves its original online repository.
    overrides={'pretrained_path':path.as_posix()} if name=='ecapa' else {}
    return cls.from_hparams(source=str(path),savedir=str(path/'runtime'),overrides=overrides,
                            run_opts={'device':DEVICE},local_strategy=LocalStrategy.NO_LINK)


@lru_cache(maxsize=1)
def wavlm():
    from transformers import WavLMModel
    return WavLMModel.from_pretrained(WEIGHTS/'wavlm',local_files_only=True).eval().to(DEVICE)


def target(x):
    # SpeechBrain's published LJSpeech generator expects Slaney log magnitudes.
    from speechbrain.lobes.models.FastSpeech2 import mel_spectogram
    signal=torchaudio.functional.resample(torch.from_numpy(x),SR,RATE)
    mel,_=mel_spectogram(audio=signal,sample_rate=RATE,hop_length=HOP,win_length=None,
        n_mels=80,n_fft=1024,f_min=0.,f_max=8000.,power=1,normalized=False,
        min_max_energy_norm=True,norm='slaney',mel_scale='slaney',compression=True)
    return mel.reshape(80,-1).T.contiguous(),signal.numpy()


def resize(h,n):
    return F.interpolate(h.T[None],size=n,mode='linear',align_corners=False)[0].T


@torch.no_grad()
def inputs(x,mode,c):
    mel=librosa.feature.melspectrogram(y=x,sr=SR,n_fft=c['fft'],win_length=c['window'],
                                      hop_length=c['hop'],n_mels=c['mels'],power=1.)
    n=1+int(len(x)*RATE/SR/HOP)
    h=resize(torch.from_numpy(np.log(np.maximum(mel.T,1e-5))),n)
    h=(h-h.mean(0))/h.std(0).clamp_min(.1)
    spk=torch.zeros(192)
    if mode=='proposed':
        audio=torch.from_numpy(x).unsqueeze(0).to(DEVICE)
        if c['ssl']:
            # Freeze WavLM and sample the last hidden layer on the decoder clock.
            z=wavlm()(F.layer_norm(audio,(len(x),))).last_hidden_state[0].cpu()
            h=torch.cat([h,resize(z,n)],1)
        if c['speaker']:
            spk=speechbrain('ecapa').encode_batch(audio).reshape(192).cpu()
    return h.float(),spk.float()


def align(x,y):
    # Cosine DTW over cepstra without the energy coefficient. Average repeated frames.
    def cep(z):
        a=librosa.feature.mfcc(S=z.numpy().T,n_mfcc=16)[1:]
        return librosa.util.normalize(a,axis=0)
    _,path=librosa.sequence.dtw(X=cep(x),Y=cep(y),metric='euclidean')
    path=path[::-1]
    idx=np.bincount(path[:,0],weights=path[:,1])/np.bincount(path[:,0])
    return torch.from_numpy(np.rint(idx).astype(np.int64))


def read_rows(folder,synthetic=False):
    folder=Path(folder).resolve()
    with (folder/'metadata.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    seen={}
    for r in rows:
        kind=r.get('data_kind','real-consented-pair')
        if synthetic:
            allowed=kind=='synthetic-pseudowhisper' and r.get('consent')=='public-license' and r.get('license')=='CC BY 4.0' and bool(r.get('source_sha256'))
        else:
            allowed=kind=='real-consented-pair' and r.get('consent','').lower()=='true'
        if r['split'] not in ('train','validation','test') or not allowed:
            raise ValueError('Invalid split or data provenance for this training mode')
        if seen.setdefault(r['speaker'],r['split'])!=r['split']:
            raise ValueError('Speaker leakage')
        for k in ('whisper','normal'):
            path=(folder/r[k]).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                raise ValueError('Invalid audio path')
            r[k]=str(path)
    return rows


class Pairs(Dataset):
    def __init__(self,rows,split,mode,c,cache):
        self.rows=[r for r in rows if r['split']==split]
        self.mode,self.c,self.cache=mode,c,Path(cache)
        self.cache.mkdir(exist_ok=True,parents=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        a,b=[Path(r[k]).read_bytes() for k in ('whisper','normal')]
        key=hashlib.sha256(a+b+self.mode.encode()+json.dumps(self.c,sort_keys=True).encode()).hexdigest()
        path=self.cache/(key+'.pt')
        if path.exists():
            return torch.load(path,weights_only=True,map_location='cpu')
        x=clean(decode(a),self.c['denoise'])
        y=clean(decode(b),False)
        feat,spk=inputs(x,self.mode,self.c)
        mel,signal=target(y)
        if r.get('data_kind')=='synthetic-pseudowhisper':
            ids=torch.linspace(0,len(mel)-1,len(feat)).round().long()
        else:
            source,_=target(x)
            ids=align(resize(source,len(feat)),mel)
        pitch,_,_=librosa.pyin(signal,sr=RATE,fmin=65,fmax=450,frame_length=1024,hop_length=HOP)
        pitch=torch.from_numpy(np.nan_to_num(pitch)).float()
        item=(feat,mel[ids],pitch[ids.clamp_max(len(pitch)-1)],spk)
        torch.save(item,path)
        return item


def collate(batch,limit=0):
    parts=[]
    for x,y,p,s in batch:
        if limit and len(x)>limit:
            i=np.random.randint(0,len(x)-limit+1)
            x,y,p=x[i:i+limit],y[i:i+limit],p[i:i+limit]
        parts.append((x,y,p,s))
    x,y,p,s=zip(*parts)
    return (*(pad_sequence(z,batch_first=True) for z in (x,y,p)),torch.stack(s),torch.tensor(list(map(len,x))))
