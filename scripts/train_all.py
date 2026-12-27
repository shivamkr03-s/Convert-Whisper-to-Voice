"""Validate private paired data, then train/evaluate all three research architectures."""
import argparse,csv,subprocess,sys,wave,os,uuid
from pathlib import Path
from collections import Counter
from ml.private_paths import require_private_path,private_root,isolated_run_env,real_weights_path,real_results_path

def validate(root,pilot):
    manifest=root/'metadata.csv'
    if not manifest.is_file(): raise ValueError('No metadata.csv. Export consented browser pairs and run scripts/import_browser_pairs.py first.')
    rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig')))
    speaker_splits={}; files=set(); counts=Counter()
    for r in rows:
        if r.get('consent','').lower()!='true' or not r.get('speaker') or not r.get('transcript'): raise ValueError('Missing consent, speaker or transcript')
        split=r.get('split')
        if split not in ('train','validation','test') or speaker_splits.setdefault(r['speaker'],split)!=split: raise ValueError('Invalid split or speaker leakage')
        counts[split]+=1
        for kind in ('normal','whisper'):
            f=(root/r[kind]).resolve()
            if not f.is_relative_to(root) or not f.is_file() or f in files: raise ValueError(f'Missing or duplicate audio file: {kind}')
            files.add(f)
            with wave.open(str(f),'rb') as w:
                if not .35<=w.getnframes()/w.getframerate()<=30.05: raise ValueError('Clip duration outside supported range')
    if not counts['train']: raise ValueError('No training data')
    if not pilot and (len(speaker_splits)<3 or not counts['validation'] or not counts['test']): raise ValueError('Research run requires at least three speakers and nonempty disjoint train, validation, test splits')
    print('Validated pairs by split:',dict(counts),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=private_root()/'manual-pairs')
    p.add_argument('--epochs',type=int)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    root=args.data.resolve()
    validate(root,args.pilot)
    if args.check_only:return
    root=require_private_path(root)
    provided=(os.getenv('SWAR_REAL_WEIGHTS'),os.getenv('SWAR_REAL_RESULTS'))
    if bool(provided[0])!=bool(provided[1]):raise ValueError('Configure both private real output directories or neither.')
    if all(provided):
        require_private_path(real_weights_path());require_private_path(real_results_path())
        if real_weights_path().exists() or real_results_path().exists():raise ValueError('Choose a fresh private run directory.')
        env=dict(os.environ)
    else:
        run=private_root()/'manual-runs'/uuid.uuid4().hex[:12]
        env=isolated_run_env(run)
        print('Private research run:',run,flush=True)
    repo=Path(__file__).resolve().parents[1]
    for mode in ('baseline','conformer','proposed'):
        cmd=[sys.executable,'-m','ml.train','--mode',mode,'--data',str(root)]
        if args.epochs: cmd+=['--epochs',str(args.epochs)]
        if args.pilot:cmd+=['--pilot']
        subprocess.run(cmd,cwd=repo,env=env,check=True)
        if not args.pilot:
            subprocess.run([sys.executable,'-m','ml.evaluate','--mode',mode,'--data',str(root),'--speaker','--asr'],cwd=repo,env=env,check=True)
    print('All requested training processes completed. Review held-out metrics before deployment; pilot weights are not deployable.')
if __name__=='__main__':main()
