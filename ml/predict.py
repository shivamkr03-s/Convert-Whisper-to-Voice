from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np
import torch
from ml.audio import decode,clean,wav
from ml.features import inputs,DEVICE,WEIGHTS,RATE,speechbrain,ROOT
from ml.models import Mapper


@lru_cache(maxsize=1)
def asr():
    from faster_whisper import WhisperModel
    return WhisperModel(str(WEIGHTS/'asr'),device='cpu',compute_type='int8',local_files_only=True)


def recognize(x):
    segments,_=asr().transcribe(x,language='hi',beam_size=4,task='transcribe',vad_filter=False,
                                condition_on_previous_text=False)
    text=' '.join(s.text.strip() for s in segments).strip()
    if not text:
        raise ValueError('No Hindi transcript detected. Try a clearer recording.')
    return text


@lru_cache(maxsize=1)
def tts():
    from transformers import VitsModel,AutoTokenizer
    path=WEIGHTS/'tts'
    return AutoTokenizer.from_pretrained(path,local_files_only=True),VitsModel.from_pretrained(
        path,local_files_only=True).to(DEVICE).eval()


@lru_cache(maxsize=1)
def load(mode,mtime):
    checkpoint=torch.load(WEIGHTS/(mode+'.pt'),map_location='cpu',weights_only=True)
    if checkpoint['mode']!=mode or checkpoint.get('pilot',True) or checkpoint.get('synthetic',False) or checkpoint['epoch']<1:
        raise ValueError('Install a trained, validation-selected checkpoint')
    c=checkpoint['config']
    model=Mapper(mode,c)
    model.load_state_dict(checkpoint['model'])
    return model.to(DEVICE).eval(),c


@lru_cache(maxsize=1)
def load_experimental(mode,mtime):
    checkpoint=torch.load(ROOT/'results'/(mode+'-synthetic')/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint.get('mode')!=mode or not checkpoint.get('synthetic') or checkpoint.get('pilot',True) or checkpoint.get('epoch',0)<1:
        raise ValueError('Expected trained, labeled synthetic research checkpoint')
    c=checkpoint['config'];model=Mapper(mode,c)
    model.load_state_dict(checkpoint['model'])
    return model.to(DEVICE).eval(),c


@lru_cache(maxsize=1)
def load_residual_experimental(mode,mtime):
    from ml.residual import ResidualMapper
    checkpoint=torch.load(ROOT/'results'/(mode+'-residual-synthetic')/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint.get('mode')!=mode or not checkpoint.get('synthetic') or not checkpoint.get('residual') or checkpoint.get('epoch',0)<1:
        raise ValueError('Expected trained, labeled synthetic residual checkpoint')
    c=checkpoint['config']
    model=ResidualMapper(mode,c)
    model.load_state_dict(checkpoint['model'])
    return model.to(DEVICE).eval(),c


@torch.no_grad()
def predict(x,mode):
    if mode=='regen':
        text=recognize(x)
        tokenizer,model=tts()
        tokens=tokenizer(text,return_tensors='pt').to(DEVICE)
        if tokens.input_ids.shape[-1]<3:
            raise ValueError('No supported Hindi text to synthesize')
        y=model(**tokens).waveform[0].cpu().numpy()
        return y,model.config.sampling_rate,text
    if mode in ('baseline_residual_exp','conformer_residual_exp','proposed_residual_exp'):
        from ml.residual import residual_inputs
        mode=mode.removesuffix('_residual_exp')
        path=ROOT/'results'/(mode+'-residual-synthetic')/'best.pt'
        model,c=load_residual_experimental(mode,path.stat().st_mtime_ns)
        h,s=residual_inputs(x,mode,c)
        mel,_,_=model(h[None].to(DEVICE),torch.tensor([len(h)],device=DEVICE),s[None].to(DEVICE))
        y=speechbrain('hifigan').decode_batch(mel.transpose(1,2)).reshape(-1).cpu().numpy()
        if not np.isfinite(y).all() or y.std()<1e-6:raise ValueError('Invalid residual vocoder output')
        return y/max(1.,np.max(np.abs(y))),RATE,''
    if mode in ('baseline_exp','conformer_exp','proposed_exp'):
        mode=mode.removesuffix('_exp')
        path=ROOT/'results'/(mode+'-synthetic')/'best.pt'
        model,c=load_experimental(mode,path.stat().st_mtime_ns)
        return synthesize_direct(x,mode,model,c)
    if mode not in ('baseline','conformer','proposed'):
        raise ValueError('Unknown model')
    model,c=load(mode,(WEIGHTS/(mode+'.pt')).stat().st_mtime_ns)
    return synthesize_direct(x,mode,model,c)

@torch.no_grad()
def synthesize_direct(x,mode,model,c):
    h,s=inputs(x,mode,c)
    mel,_,_=model(h[None].to(DEVICE),torch.tensor([len(h)],device=DEVICE),s[None].to(DEVICE))
    y=speechbrain('hifigan').decode_batch(mel.transpose(1,2)).reshape(-1).cpu().numpy()
    if not np.isfinite(y).all() or y.std()<1e-6:
        raise ValueError('Invalid vocoder output')
    return y/max(1.,np.max(np.abs(y))),RATE,''


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=['baseline','conformer','proposed','regen'],default='baseline')
    a=p.parse_args()
    y,rate,transcript=predict(clean(decode(a.source.read_bytes())),a.mode)
    if transcript:
        print(transcript)
    with a.output.open('xb') as file:
        file.write(wav(y,rate))
