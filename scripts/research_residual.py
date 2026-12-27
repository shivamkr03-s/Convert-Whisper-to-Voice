"""Validation-selected GPU residual experiment. Synthetic-only; never deploys."""
import argparse, json, hashlib, time, random
from functools import partial
from pathlib import Path
import numpy as np
import torch, torchaudio
from torch.utils.data import DataLoader
from jiwer import wer,cer
from ml.audio import decode,clean
from ml.features import ROOT,DEVICE,RATE,read_rows,collate,speechbrain,inputs
from ml.models import Mapper
from ml.residual import ResidualMapper,ResidualPairs,residual_inputs
from ml.predict import recognize,synthesize_direct
from ml.train import epoch,save

def score(model,rows,mode,c,residual):
    model.eval();refs=[];hyps=[];vocoder=speechbrain('hifigan')
    with torch.inference_mode():
        for row in rows:
            x=clean(decode(Path(row['whisper']).read_bytes()),c['denoise'])
            if residual:
                h,s=residual_inputs(x,mode,c)
                mel,_,_=model(h[None].to(DEVICE),torch.tensor([len(h)],device=DEVICE),s[None].to(DEVICE))
                y=vocoder.decode_batch(mel.transpose(1,2)).flatten().cpu()
                y=torchaudio.functional.resample(y,RATE,16000).numpy()
                y=y/max(1.,abs(y).max())
            else:
                v,rate,_=synthesize_direct(x,mode,model,c)
                y=torchaudio.functional.resample(torch.from_numpy(v),rate,16000).numpy()
            refs.append(row['transcript'].strip())
            try:hyps.append(recognize(y))
            except ValueError:hyps.append('')
    return {'WER':wer(refs,hyps),'CER':cer(refs,hyps),'utterances':len(rows),'speakers':len(set(r['speaker'] for r in rows))}

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--mode',choices=['baseline','conformer','proposed'],default='conformer')
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if DEVICE!='cuda':raise RuntimeError('This experiment requires CUDA; do not label CPU training as GPU')
    if args.epochs<1 or args.epochs>30:raise ValueError('Choose 1 to 30 exploratory epochs')
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    rows=read_rows(args.data,synthetic=True)
    signature=hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest()
    old=torch.load(ROOT/'results'/(args.mode+'-synthetic')/'best.pt',map_location='cpu',weights_only=True)
    if old.get('signature')!=signature or not old.get('synthetic'):raise ValueError('Synthetic pilot provenance mismatch')
    c=old['config'].copy();c.update(batch=1,accumulate=8,max_frames=384,epochs=args.epochs,lr=.0002)
    random.seed(c['seed']);torch.manual_seed(c['seed']);np.random.seed(c['seed']);torch.set_num_threads(4)
    print('ACTUAL GPU',torch.cuda.get_device_name(0),flush=True)
    selection=[];seen=set()
    for r in rows:
        if r['split']=='validation' and r['speaker'] not in seen:
            seen.add(r['speaker']);selection.append(r)
        if len(selection)==10:break
    if len(selection)<3:raise ValueError('Insufficient validation speakers')
    report={'domain':'synthetic-pseudowhisper','partition':'validation only; do not interpret as held-out test','device':torch.cuda.get_device_name(0),'signature':signature,'mode':args.mode,'history':[]}
    def write():
        tmp=folder/'report.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(folder/'report.json')
    incumbent=Mapper(args.mode,old['config']).to(DEVICE).eval();incumbent.load_state_dict(old['model'])
    report['incumbent']=score(incumbent,selection,args.mode,old['config'],False);write()
    print('Incumbent validation',report['incumbent'],flush=True)
    del incumbent,old;torch.cuda.empty_cache()
    model=ResidualMapper(args.mode,c).to(DEVICE)
    report['zero_residual']=score(model,selection,args.mode,c,True);write()
    print('Zero residual',report['zero_residual'],flush=True)
    train=ResidualPairs(rows,'train',args.mode,c,args.data/'residual-feature-cache')
    val=ResidualPairs(rows,'validation',args.mode,c,args.data/'residual-feature-cache')
    trainloader=DataLoader(train,batch_size=c['batch'],shuffle=True,collate_fn=partial(collate,limit=c['max_frames']))
    valloader=DataLoader(val,batch_size=1,collate_fn=collate)
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr']);scaler=torch.amp.GradScaler('cuda')
    best_loss=float('inf')
    for e in range(1,args.epochs+1):
        started=time.perf_counter()
        train_stats=epoch(model,trainloader,c,opt,scaler)
        valid=epoch(model,valloader,c)
        row={'epoch':e,'train':train_stats['total'],'validation':valid['total'],'seconds':time.perf_counter()-started}
        report['history'].append(row);write();print(row,flush=True)
        state={'model':model.state_dict(),'config':c,'mode':args.mode,'signature':signature,'epoch':e,'synthetic':True,'residual':True}
        save(folder/'last.pt',state)
        if valid['total']<best_loss:best_loss=valid['total'];save(folder/'best-loss.pt',state)
        if e in {3,args.epochs}:
            save(folder/('epoch-'+str(e)+'.pt'),state)
            row['validation_asr']=score(model,selection,args.mode,c,True);write()
            print('Validation ASR',row['validation_asr'],flush=True)
    print('RESIDUAL_EXPERIMENT_COMPLETE',flush=True)
if __name__=='__main__':main()
