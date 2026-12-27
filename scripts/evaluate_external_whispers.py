"""Independent real English whisper/normal acoustic test, not a Hindi benchmark."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch,librosa
from ml.audio import SR,clean,decode,harmonic
from ml.evaluate import embedding,measure
from ml.features import DEVICE,ROOT
from ml.predict import predict

MODES=('raw-whisper','harmonic-dsp','baseline_residual_exp','conformer_residual_exp','proposed_residual_exp')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    raw=a.manifest.read_bytes();data=json.loads(raw);folder=a.manifest.parent.resolve()
    if data['license']!='CC BY-NC 4.0' or 'evaluation only' not in data['use']:
        raise ValueError('Expected the noncommercial external evaluation manifest')
    ids=set();pairs=[]
    for row in data['records']:
        if (row['domain'],row['language'],row['split'])!=('real-recorded-whisper','en','external-evaluation-only'):
            raise ValueError('Wrong dataset domain')
        key=(row['speaker'],row['sentence_id'])
        if key in ids:raise ValueError('Duplicate pair')
        ids.add(key);samples=[]
        for mode in ('whisper','normal'):
            f=(folder/row[mode]['path']).resolve()
            if not f.is_relative_to(folder):raise ValueError('Untrusted path')
            b=f.read_bytes()
            if hashlib.sha256(b).hexdigest()!=row[mode]['sha256']:raise ValueError('Audio digest mismatch')
            samples.append(clean(decode(b),False,trim=False))
        pairs.append((row['speaker'],*samples))
    speakers={x[0] for x in pairs}
    if len(speakers)<3 or len(pairs)<18:raise ValueError('Insufficient independent pairs')
    outcome={'domain':'genuine-recorded-English-whisper','language':'en','scope':'external evaluation only, no training or Hindi accuracy claim','source':data['source'],'license':data['license'],'manifest_sha256':hashlib.sha256(raw).hexdigest(),'pairs':len(pairs),'speakers':len(speakers),'device':DEVICE,'results':{}}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        ref_embeddings=[embedding(ref) for _,_,ref in pairs]
        for mode in MODES:
            metrics=[]
            if mode.endswith('_residual_exp'):
                ck=ROOT/'results'/(mode.removesuffix('_residual_exp')+'-residual-synthetic')/'best.pt'
                sha=hashlib.sha256(ck.read_bytes()).hexdigest()
            else:sha=None
            for i,(_,x,ref) in enumerate(pairs):
                start=time.perf_counter()
                if mode=='raw-whisper':y=x
                elif mode=='harmonic-dsp':y=harmonic(clean(x))
                else:
                    y,rate,_=predict(clean(x),mode)
                    if rate!=SR:y=librosa.resample(y,orig_sr=rate,target_sr=SR)
                if not np.isfinite(y).all() or len(y)==0:raise ValueError('Invalid output')
                elapsed=time.perf_counter()-start
                m=measure(ref,y)
                m['Speaker cosine']=torch.cosine_similarity(embedding(y),ref_embeddings[i],dim=0).item()
                m['RTF']=elapsed*SR/len(x);metrics.append(m)
                if (i+1)%6==0:print(mode,i+1,'/',len(pairs),flush=True)
            scores={k:float(np.mean(values)) if (values:=[m[k] for m in metrics if m[k] is not None and np.isfinite(m[k])]) else None for k in metrics[0]}
            scores['Checkpoint SHA256']=sha
            outcome['results'][mode]=scores
            temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(outcome,indent=2,allow_nan=False),encoding='utf-8');temp.replace(a.output)
            print(mode,scores,flush=True)
    print('External acoustic benchmark complete',flush=True)

if __name__=='__main__':main()
