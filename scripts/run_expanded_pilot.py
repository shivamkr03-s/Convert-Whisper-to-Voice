"""Run one isolated synthetic-data expansion and private Conformer candidate."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from filelock import FileLock
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--additional',type=int,default=240)
    a=p.parse_args()
    base,data,run=a.base.resolve(),a.data.resolve(),a.run.resolve()
    if any('onedrive' in str(x).casefold() for x in (data,run)) or run.exists():
        raise ValueError('Use a fresh private run and a non-synced dataset')
    run.parent.mkdir(parents=True,exist_ok=True)
    status=run.parent/(run.name+'-status.json')
    def mark(stage,**extra):
        tmp=status.with_suffix('.tmp')
        tmp.write_text(json.dumps({'stage':stage,'updated_unix':time.time(),**extra},indent=2),encoding='utf8')
        tmp.replace(status)
        print('STAGE',stage,flush=True)
    def call(module,*args):subprocess.run([sys.executable,'-u','-m',module,*map(str,args)],check=True)
    with FileLock(str(run.parent/(run.name+'.lock')),timeout=0):
        try:
            mark('collecting')
            call('scripts.expand_synthetic_hindi','--base',base,'--output',data,'--additional',a.additional)
            mark('auditing')
            call('scripts.audit_synthetic_hindi','--data',data)
            mark('training')
            call('scripts.train_expanded_residual','--data',data,'--base',base,'--output',run,'--epochs',3)
            selected=json.loads((run/'report.json').read_text(encoding='utf8'))['selected']
            if selected=='incumbent':
                mark('complete',selected=selected,result='Expanded candidate did not improve validation; retain incumbent.')
                return
            mark('evaluating',selected=selected)
            call('scripts.evaluate_residual','--data',data,'--checkpoint',run/'best.pt','--output',run/'heldout-asr.json')
            call('scripts.complete_residual_metrics','--data',data,'--checkpoint',run/'best.pt','--asr-report',run/'heldout-asr.json','--output',run/'heldout-metrics.json')
            mark('complete',selected=selected,result='Candidate evaluated; review quality against incumbent before any activation.')
        except Exception as e:
            mark('failed',error_type=type(e).__name__,result=str(e)[:500]);raise
if __name__=='__main__':main()
