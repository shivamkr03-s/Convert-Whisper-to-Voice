import argparse
import json
import random
import hashlib
from functools import partial
from pathlib import Path
from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from ml.features import ROOT,DEVICE,WEIGHTS,Pairs,collate,read_rows
from ml.models import Mapper,loss
from ml.private_paths import require_private_path,real_weights_path,real_results_path


def epoch(model,loader,c,optimizer=None,scaler=None):
    training=optimizer is not None
    model.train(training)
    values=[]
    if training:
        optimizer.zero_grad(set_to_none=True)
    for i,batch in enumerate(loader):
        x,y,p,s,l=[z.to(DEVICE) for z in batch]
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=DEVICE,enabled=DEVICE=='cuda'):
                out=model(x,l,s)
            objective,stats=loss(out,y,p,l,c['pitch'])
            if not torch.isfinite(objective):
                raise ValueError('Non-finite loss. Inspect features and alignment.')
            if training:
                k=c['accumulate']
                group_size=min(k,len(loader)-(i//k)*k)
                scaler.scale(objective/group_size).backward()
                if (i+1)%k==0 or i+1==len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),c['clip'])
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
        values.append(dict(total=objective.item(),**stats))
    return {k:float(np.mean([r[k] for r in values])) for k in values[0]}


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['baseline','conformer','proposed'],default='baseline')
    parser.add_argument('--data',type=Path,default=ROOT/'dataset')
    parser.add_argument('--config',type=Path,default=ROOT/'ml/config.json')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--epochs',type=int)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--pilot',action='store_true',help='Training-only smoke run. Never install pilot weights.')
    group.add_argument('--synthetic',action='store_true',help='Pseudo-whisper pretraining; separate weights.')
    args=parser.parse_args()
    c=json.loads(args.config.read_text(encoding='utf-8-sig'))
    if args.epochs:
        c['epochs']=args.epochs
    if DEVICE=='cuda' and torch.cuda.get_device_properties(0).total_memory<=7*2**30:
        c.update(batch=1,accumulate=8,max_frames=min(384,c['max_frames']))
    random.seed(c['seed'])
    torch.manual_seed(c['seed'])
    np.random.seed(c['seed'])
    if not args.synthetic:args.data=require_private_path(args.data)
    rows=read_rows(args.data,synthetic=args.synthetic)
    signature=hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest()
    train,val,test=[Pairs(rows,k,args.mode,c,args.data/'features') for k in ('train','validation','test')]
    if not train or (not args.pilot and (not val or not test)):
        raise ValueError('Export at least 3 speakers or use --pilot for a training-only check.')
    folder=(ROOT/'results' if args.synthetic else real_results_path())/(args.mode+('-synthetic' if args.synthetic else '-pilot' if args.pilot else ''))
    folder.mkdir(exist_ok=True,parents=True)
    # A resumed synthetic run must never race the same mode or erase a valid run.
    if args.synthetic:
        with FileLock(str(folder/'run.lock')):
            args.resume=args.resume or (folder/'last.pt').is_file()
            return train_run(args,c,signature,train,val,test,folder)
    return train_run(args,c,signature,train,val,test,folder)


def train_run(args,c,signature,train,val,test,folder):
    bestpath=folder/'best.pt' if args.pilot or args.synthetic else real_weights_path()/(args.mode+'.pt')
    bestpath.parent.mkdir(exist_ok=True,parents=True)
    if not args.synthetic and not args.resume and bestpath.exists():raise ValueError('Private checkpoint already exists; choose a fresh run or explicitly resume.')
    train_loader=DataLoader(train,batch_size=c['batch'],shuffle=True,collate_fn=partial(collate,limit=c['max_frames']))
    val_loader=DataLoader(val,batch_size=1,collate_fn=collate)
    model=Mapper(args.mode,c).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'])
    scaler=torch.amp.GradScaler('cuda',enabled=DEVICE=='cuda')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5)
    history=[]
    best=float('inf')
    stale=0
    if args.resume:
        state=torch.load(folder/'last.pt',weights_only=True,map_location='cpu')
        if not bestpath.exists():
            raise ValueError('Restore the previous best checkpoint before resuming')
        if bool(state.get('synthetic',False))!=args.synthetic or state['signature']!=signature or any(state['config'][k]!=v for k,v in c.items() if k!='epochs'):
            raise ValueError('Configuration or dataset changed. Start a new run.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        scheduler.load_state_dict(state['scheduler'])
        history,best,stale=state['history'],state['best'],state['stale']
    else:
        (folder/'metrics.json').unlink(missing_ok=True)
    log=SummaryWriter(str(folder/'events'))
    print(DEVICE,args.mode,c,flush=True)
    for ep in range(len(history)+1,c['epochs']+1):
        train_stats=epoch(model,train_loader,c,opt,scaler)
        valid=epoch(model,val_loader,c) if not args.pilot else None
        score=(valid or train_stats)['total']
        scheduler.step(score)
        row=dict(epoch=ep,train=train_stats['total'],validation=valid['total'] if valid else None,
                 lr=opt.param_groups[0]['lr'],mel=(valid or train_stats)['mel'],pitch=(valid or train_stats)['pitch'])
        history.append(row)
        for name,value in row.items():
            if value is not None:
                log.add_scalar(name,value,ep)
        print(row,flush=True)
        weights=dict(model=model.state_dict(),config=c,mode=args.mode,epoch=ep,signature=signature,pilot=args.pilot,synthetic=args.synthetic)
        if score<best:
            save(bestpath,weights)
            best,stale=score,0
        else:
            stale+=1
        save(folder/'last.pt',dict(**weights,optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                                   scheduler=scheduler.state_dict(),history=history,best=best,stale=stale))
        tmp=folder/'history.tmp'
        tmp.write_text(json.dumps(history))
        tmp.replace(folder/'training-history.json')
        if stale>=c['patience']:
            break
    log.close()
    if not args.pilot:
        print('Best weights:',bestpath,'Run python -m ml.evaluate --mode',args.mode,'--data',args.data)


if __name__=='__main__':
    main()
