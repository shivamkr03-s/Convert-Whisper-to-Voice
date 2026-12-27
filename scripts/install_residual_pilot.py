"""Install a verified synthetic residual pilot privately; never real weights."""
import argparse,hashlib,json,math,shutil
from pathlib import Path
import torch
from ml.features import ROOT

def main():
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--report',type=Path,required=True)
 p.add_argument('--history',type=Path,required=True)
 a=p.parse_args()
 report=json.loads(a.report.read_text())
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 mode=state.get('mode')
 if mode not in ('baseline','conformer','proposed') or not state.get('synthetic') or not state.get('residual') or state.get('epoch',0)<1:raise ValueError('Expected trained synthetic residual checkpoint')
 sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
 old=json.loads((ROOT/'results'/(mode+'-synthetic')/'metrics.json').read_text())
 if not (report.get('Validation selected') is True and report.get('model')=='residual-'+mode and report.get('Evaluation')=='synthetic-held-out-speakers' and report.get('Data domain')=='synthetic-pseudowhisper' and report.get('Utterances')==old.get('Utterances')==31 and report.get('Speakers')==old.get('Speakers')==13 and report.get('Checkpoint SHA256')==sha and report.get('Dataset SHA256')==state['signature']==old.get('Dataset SHA256') and all(isinstance(report.get(k),(int,float)) and math.isfinite(report[k]) for k in ('WER','CER','Speaker cosine')) and report['WER']<old['WER']):
  raise ValueError('Test report does not verify improvement and matching provenance')
 out=ROOT/'results'/(mode+'-residual-synthetic')
 out.mkdir(exist_ok=False)
 shutil.copy2(a.checkpoint,out/'best.pt');shutil.copy2(a.report,out/'metrics.json')
 history=json.loads(a.history.read_text())['history']
 (out/'training-history.json').write_text(json.dumps(history,indent=2))
 print('Installed local synthetic residual pilot:',mode,flush=True)
if __name__=='__main__':main()
