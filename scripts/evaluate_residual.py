"""Evaluate a validation-selected residual checkpoint on a frozen partition.

No tuning on the test partition. Outputs aggregate errors only.
"""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from ml.features import read_rows,DEVICE
from ml.residual import ResidualMapper
from scripts.research_residual import score

def main():
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--data',required=True,type=Path)
 p.add_argument('--checkpoint',required=True,type=Path)
 p.add_argument('--output',required=True,type=Path)
 p.add_argument('--split',choices=['validation','test'],default='test')
 a=p.parse_args()
 signature=hashlib.sha256((a.data/'metadata.csv').read_bytes()).hexdigest()
 s=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if not s.get('residual') or not s.get('synthetic') or s.get('epoch',0)<1 or s.get('signature')!=signature:
  raise ValueError('Invalid trained synthetic residual checkpoint or dataset mismatch')
 rows=[r for r in read_rows(a.data,synthetic=True) if r['split']==a.split]
 if not rows:raise ValueError('Empty frozen evaluation partition')
 model=ResidualMapper(s['mode'],s['config']).to(DEVICE).eval()
 model.load_state_dict(s['model'])
 print('Evaluating',a.split,len(rows),'utterances, epoch',s['epoch'],'device',DEVICE,flush=True)
 start=time.perf_counter()
 metrics=score(model,rows,s['mode'],s['config'],True)
 result={'Evaluation':'synthetic-held-out-speakers' if a.split=='test' else 'synthetic-validation-speakers','Data domain':'synthetic-pseudowhisper','model':'residual-'+s['mode'],'Epoch':s['epoch'],'Dataset SHA256':signature,'Checkpoint SHA256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'Device':DEVICE,**metrics,'elapsed_seconds':time.perf_counter()-start}
 a.output.parent.mkdir(parents=True,exist_ok=True)
 tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.output)
 print(json.dumps(result),flush=True)

if __name__=='__main__':main()
