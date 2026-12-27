"""Add acoustic and speaker metrics to an already validation-selected test."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch,torchaudio
from ml.audio import decode,clean
from ml.features import DEVICE,RATE,read_rows,speechbrain
from ml.evaluate import measure,embedding
from ml.residual import ResidualMapper,residual_inputs

def main():
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--data',type=Path,required=True)
 p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--asr-report',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
 signature=hashlib.sha256((a.data/'metadata.csv').read_bytes()).hexdigest()
 asr=json.loads(a.asr_report.read_text())
 validation=json.loads((a.checkpoint.parent/'report.json').read_text())
 candidates=[r for r in validation['history'] if 'validation_asr' in r]
 if not candidates:raise ValueError('Missing validation selection history')
 best=min(candidates,key=lambda r:(r['validation_asr']['WER'],r['validation_asr']['CER'],r['epoch']))
 if best['epoch']!=state['epoch'] or validation['signature']!=signature or validation['mode']!=state['mode']:
  raise ValueError('Checkpoint not selected on the frozen validation partition')
 if not state.get('residual') or not state.get('synthetic') or state.get('epoch',0)<1 or state['signature']!=signature or asr.get('Checkpoint SHA256')!=sha or asr.get('Dataset SHA256')!=signature or asr.get('Evaluation')!='synthetic-held-out-speakers':
  raise ValueError('Checkpoint or frozen test report identity mismatch')
 rows=[r for r in read_rows(a.data,synthetic=True) if r['split']=='test']
 if len(rows)!=asr['utterances'] or len(set(r['speaker'] for r in rows))!=asr['speakers']:raise ValueError('Test partition mismatch')
 c=state['config'];mode=state['mode']
 model=ResidualMapper(mode,c).to(DEVICE).eval();model.load_state_dict(state['model'])
 vocoder=speechbrain('hifigan');metrics=[]
 with torch.inference_mode():
  for i,r in enumerate(rows):
   x=clean(decode(Path(r['whisper']).read_bytes()),c['denoise'])
   ref=clean(decode(Path(r['normal']).read_bytes()),False)
   tick=time.perf_counter()
   h,s=residual_inputs(x,mode,c)
   mel,_,_=model(h[None].to(DEVICE),torch.tensor([len(h)],device=DEVICE),s[None].to(DEVICE))
   y=vocoder.decode_batch(mel.transpose(1,2)).flatten().cpu()
   y=torchaudio.functional.resample(y,RATE,16000).numpy()
   y=y/max(1.,abs(y).max())
   elapsed=time.perf_counter()-tick
   item=measure(ref,y)
   item['Speaker cosine']=torch.cosine_similarity(embedding(y),embedding(ref),dim=0).item()
   item['RTF']=elapsed*16000/len(x)
   item['seconds']=elapsed
   metrics.append(item)
   print(f'{mode}: acoustic/speaker {i+1}/{len(rows)}',flush=True)
 report={k:float(np.mean(v)) if (v:=[r[k] for r in metrics if r[k] is not None]) else None for k in metrics[0]}
 report.update({'Evaluation':'synthetic-held-out-speakers','Data domain':'synthetic-pseudowhisper','model':'residual-'+mode,'Epoch':state['epoch'],'Validation selected':True,'Dataset SHA256':signature,'Checkpoint SHA256':sha,'Utterances':len(rows),'Speakers':len(set(r['speaker'] for r in rows)),'WER':asr['WER'],'CER':asr['CER'],'ASR report SHA256':hashlib.sha256(a.asr_report.read_bytes()).hexdigest(),'Device':DEVICE,'PESQ':None,'STOI':None,'MOS':None})
 a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(a.output)
 print(json.dumps(report),flush=True)
if __name__=='__main__':main()
