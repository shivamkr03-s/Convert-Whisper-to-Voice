"""Warm-start a private residual Conformer experiment on expanded synthetic training only."""
import argparse,csv,hashlib,json,random,time
from pathlib import Path
from functools import partial
import numpy as np
import torch
from torch.utils.data import DataLoader
from ml.features import DEVICE,ROOT,read_rows,collate
from ml.residual import ResidualMapper,ResidualPairs
from ml.train import epoch,save
from scripts.research_residual import score

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=3)
    args=p.parse_args()
    if DEVICE!='cuda':raise RuntimeError('Actual CUDA required')
    if not 1<=args.epochs<=6:raise ValueError('Choose 1 to 6 epochs')
    base,data,folder=args.base.resolve(),args.data.resolve(),args.output.resolve()
    if 'onedrive' in str(folder).lower() or folder.exists():raise ValueError('Use a new non-synced candidate folder')
    base_sig=digest(base/'metadata.csv');sig=digest(data/'metadata.csv')
    provenance=json.loads((data/'provenance.json').read_text(encoding='utf8'))
    if provenance.get('frozen_base_sha256')!=base_sig or provenance.get('expanded_sha256')!=sig:raise ValueError('Expansion provenance mismatch')
    old_rows=list(csv.DictReader((base/'metadata.csv').open(encoding='utf-8-sig')))
    new_rows=list(csv.DictReader((data/'metadata.csv').open(encoding='utf-8-sig')))
    locked={r['sentence_id']:r for r in old_rows if r['split']!='train'}
    held={r['sentence_id']:r for r in new_rows if r['split']!='train'}
    if held!=locked:raise ValueError('Frozen evaluation metadata changed')
    # Byte-identical validation and test audio, no speaker leakage.
    for r in locked.values():
        for kind in ('normal','whisper'):
            a=(base/r[kind]).resolve();b=(data/r[kind]).resolve()
            if not a.is_relative_to(base) or not b.is_relative_to(data) or digest(a)!=digest(b):raise ValueError('Frozen audio changed')
    rows=read_rows(data,synthetic=True)
    train_rows=[r for r in rows if r['split']=='train']
    if len(train_rows)<=sum(r['split']=='train' for r in old_rows):raise ValueError('Training did not expand')
    selection=[];seen=set()
    for r in rows:
        if r['split']=='validation' and r['speaker'] not in seen:
            seen.add(r['speaker']);selection.append(r)
        if len(selection)==10:break
    if len(selection)!=10:raise ValueError('Expected same 10-speaker selection protocol')
    ckpt=ROOT/'research_checkpoints'/'conformer'/'best.pt'
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    if state['signature']!=base_sig or state.get('mode')!='conformer' or not state.get('residual') or not state.get('synthetic'):
        raise ValueError('Starting checkpoint is not the selected base pilot')
    if digest(ckpt)!='158112db6afec40a8fd81350f99ba391e85672075fe14fe337250132a1401050':
        raise ValueError('Starting checkpoint hash mismatch')
    c=state['config'].copy();c.update(batch=1,accumulate=8,max_frames=384,epochs=args.epochs,lr=.0001)
    random.seed(c['seed']);torch.manual_seed(c['seed']);np.random.seed(c['seed']);torch.set_num_threads(4)
    folder.mkdir(parents=True,exist_ok=False)
    report={'domain':'synthetic-pseudowhisper','signature':sig,'base_signature':base_sig,'base_checkpoint_sha256':digest(ckpt),'mode':'conformer','device':torch.cuda.get_device_name(0),'train_pairs':len(train_rows),'selection':'10 frozen validation speakers; WER then CER; incumbent eligible','history':[]}
    def write():
        tmp=folder/'report.tmp';tmp.write_text(json.dumps(report,indent=2),encoding='utf8');tmp.replace(folder/'report.json')
    model=ResidualMapper('conformer',c).to(DEVICE)
    model.load_state_dict(state['model'])
    del state
    print('GPU',report['device'],'expanded train',len(train_rows),flush=True)
    report['incumbent_validation']=score(model,selection,'conformer',c,True)
    incumbent=(report['incumbent_validation']['WER'],report['incumbent_validation']['CER'])
    best=incumbent
    report['selected']='incumbent';write();print('INCUMBENT',report['incumbent_validation'],flush=True)
    train=ResidualPairs(rows,'train','conformer',c,data/'residual-feature-cache')
    val=ResidualPairs(rows,'validation','conformer',c,data/'residual-feature-cache')
    # All feature caches are private; the held-out test is never used here.
    loader=DataLoader(train,batch_size=1,shuffle=True,collate_fn=partial(collate,limit=c['max_frames']))
    valid_loader=DataLoader(val,batch_size=1,collate_fn=collate)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr']);scaler=torch.amp.GradScaler('cuda')
    for e in range(1,args.epochs+1):
        started=time.perf_counter()
        tr=epoch(model,loader,c,optimizer,scaler)
        va=epoch(model,valid_loader,c)
        row={'epoch':e,'train':tr['total'],'validation':va['total'],'seconds':time.perf_counter()-started}
        print('EPOCH',row,flush=True)
        row['validation_asr']=score(model,selection,'conformer',c,True)
        report['history'].append(row)
        v=(row['validation_asr']['WER'],row['validation_asr']['CER'])
        state={'model':model.state_dict(),'config':c,'mode':'conformer','signature':sig,'epoch':e,'synthetic':True,'residual':True,'warm_started':True,'base_signature':base_sig}
        save(folder/('epoch-'+str(e)+'.pt'),state)
        if v<best:
            best=v;report['selected']=e
            save(folder/'best.pt',state)
        write()
        print('VALIDATION ASR',e,row['validation_asr'],'selected',report['selected'],flush=True)
    report['completed']=True;write()
    print('EXPANDED_TRAINING_COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
