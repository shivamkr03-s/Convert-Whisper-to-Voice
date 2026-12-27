"""Score actual generated audio on the frozen test partition. No simulated scores."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from filelock import FileLock
import numpy as np
import torch
import librosa
from ml.audio import SR, clean, decode, wav, harmonic
from ml.features import ROOT,WEIGHTS,DEVICE,read_rows,align,speechbrain
from ml.predict import predict,recognize,synthesize_direct
from ml.models import Mapper
from ml.private_paths import require_private_path,real_weights_path,real_results_path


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
    parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args()
    m=args.mode
    if not args.synthetic:args.data=require_private_path(args.data)
    rows=[r for r in read_rows(args.data,synthetic=args.synthetic) if r['split']=='test']
    if not rows:
        raise ValueError('No held-out speakers')
    denoise=True
    model=None
    checkpoint=None
    if m in ('baseline','conformer','proposed'):
        checkpoint=ROOT/'results'/(m+'-synthetic')/'best.pt' if args.synthetic else real_weights_path()/(m+'.pt')
        state=torch.load(checkpoint,weights_only=True,map_location='cpu')
        if bool(state.get('synthetic',False))!=args.synthetic or state.get('pilot',True):raise ValueError('Checkpoint provenance mismatch')
        if state['signature']!=hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest():
            raise ValueError('Use the exact export used for training')
        c=state['config'];denoise=c['denoise']
        if args.synthetic:
            model=Mapper(m,c).to(DEVICE).eval();model.load_state_dict(state['model'])
        del state
    folder=(ROOT/'results' if args.synthetic else real_results_path())/(m+'-synthetic' if args.synthetic else m)
    folder.mkdir(parents=True,exist_ok=True)
    if args.synthetic:
        with FileLock(str(folder/'eval.lock')):
            return score(args,m,rows,model,c if model is not None else None,checkpoint,folder,denoise)
    return score(args,m,rows,model,None,checkpoint,folder,denoise)


@torch.no_grad()
def score(args,m,rows,model,c,checkpoint,folder,denoise):
    results=[]
    refs=[]
    transcripts=[]
    # Keep private, atomic progress for synthetic pilot evaluation. Only reuse
    # results from the identical dataset, checkpoint, metric options and code.
    partial=folder/'evaluation-progress.json'
    identity={'mode':m,'dataset':hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest(),
              'checkpoint':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
              'asr':args.asr,'speaker':args.speaker,'code':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    completed=folder/'metrics.json'
    if args.synthetic and completed.is_file():
        previous=json.loads(completed.read_text())
        if previous.get('Evaluation identity')==identity and previous.get('Utterances')==len(rows):
            print(f'Already evaluated {m}: {len(rows)} utterances',flush=True)
            return
    if args.synthetic and partial.is_file():
        saved=json.loads(partial.read_text())
        if saved.get('identity')==identity:
            results=saved['results'];refs=saved['refs'];transcripts=saved['transcripts']
            if len(results)>len(rows) or (args.asr and not len(results)==len(refs)==len(transcripts)):
                raise ValueError('Invalid evaluation progress')
            print(f'Resuming {m}: {len(results)}/{len(rows)}',flush=True)
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for r in rows[len(results):]:
        x,ref=[decode(Path(r[k]).read_bytes()) for k in ('whisper','normal')]
        start=time.perf_counter()
        if m=='whisper':
            y=x
        elif m=='gain':
            y=x*.9/np.max(abs(x))
        elif m=='dsp':
            y=harmonic(clean(x))
        else:
            y,rate,_=synthesize_direct(clean(x,denoise),m,model,c) if model is not None else predict(clean(x,denoise),m)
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
        if args.synthetic:
            temp=partial.with_suffix('.tmp')
            temp.write_text(json.dumps({'identity':identity,'results':results,'refs':refs,'transcripts':transcripts},ensure_ascii=False,allow_nan=False))
            temp.replace(partial)
        print(f'Evaluated {m}: {len(results)}/{len(rows)}',flush=True)
    summary={k:float(np.mean(v)) if (v:=[r[k] for r in results if r[k] is not None]) else None for k in results[0]}
    summary['Utterances']=len(results)
    summary['Speakers']=len(set(r['speaker'] for r in rows))
    summary['Data domain']='synthetic-pseudowhisper' if args.synthetic else 'real-consented-pair'
    if args.synthetic:summary['Evaluation identity']=identity
    if m in ('baseline','conformer','proposed'):
        summary['Evaluation']='synthetic-held-out-speakers' if args.synthetic else 'held-out-speakers'
        with checkpoint.open('rb') as f:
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
    output=folder/'metrics.json'
    temp=output.with_suffix('.tmp')
    temp.write_text(json.dumps(summary,indent=2,allow_nan=False))
    temp.replace(output)
    if args.synthetic:partial.unlink(missing_ok=True)


if __name__=='__main__':
    main()
