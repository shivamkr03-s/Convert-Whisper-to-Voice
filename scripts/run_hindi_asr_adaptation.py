"""Resumable, hash-verified model download and isolated synthetic ASR experiment."""
import argparse,json,subprocess,sys,time,hashlib
from pathlib import Path
from filelock import FileLock
from scripts.train_hindi_asr_adaptation import BASE_REVISION,BASE_SHA

def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--base-data',required=True,type=Path)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--run',required=True,type=Path)
    p.add_argument('--learning-rate',type=float,default=5e-5)
    a=p.parse_args();data,base,modeldir,run=[v.resolve() for v in (a.data,a.base_data,a.model,a.run)]
    if run.exists() or any('onedrive' in str(x).casefold() for x in (data,modeldir,run)):raise ValueError('Use non-synced paths and a fresh run')
    run.parent.mkdir(parents=True,exist_ok=True)
    status=run.parent/(run.name+'-status.json')
    def mark(stage,**kw):
        tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps({'stage':stage,'updated_unix':time.time(),**kw},indent=2),encoding='utf8');tmp.replace(status);print('STAGE',stage,flush=True)
    target=modeldir/'model.safetensors';partial=modeldir/'model.safetensors.part'
    with FileLock(str(run.parent/(run.name+'.lock')),timeout=0):
        try:
            if not target.exists():
                mark('downloading')
                modeldir.mkdir(parents=True,exist_ok=True)
                # Metadata only from the pinned public checkpoint, no remote code.
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id='collabora/whisper-base-hindi',revision=BASE_REVISION,local_dir=modeldir,
                                  allow_patterns=['*.json','merges.txt','README.md'],max_workers=4)
                url=f'https://huggingface.co/collabora/whisper-base-hindi/resolve/{BASE_REVISION}/model.safetensors?download=true'
                for retry in range(4):
                    if partial.exists() and partial.stat().st_size==290403936:break
                    if partial.exists() and partial.stat().st_size>290403936:raise ValueError('Unexpected partial model length')
                    res=subprocess.run(['curl.exe','-L','--fail','--silent','--show-error','--max-time','720','--speed-limit','1024','--speed-time','45','-C','-','-o',str(partial),url])
                    size=partial.stat().st_size if partial.exists() else 0
                    print('MODEL BYTES',size,'return',res.returncode,flush=True)
                    if size==290403936:break
                    time.sleep(3)
                if not partial.exists() or partial.stat().st_size!=290403936 or digest(partial)!=BASE_SHA:raise ValueError('Incomplete or mismatched base model download; preserve partial and retry safely')
                partial.rename(target)
            if target.stat().st_size!=290403936 or digest(target)!=BASE_SHA:raise ValueError('Model checksum mismatch; do not load')
            mark('training')
            subprocess.run([sys.executable,'-u','-m','scripts.train_hindi_asr_adaptation','--data',str(data),'--base-data',str(base),'--model',str(modeldir),'--output',str(run),'--epochs','2','--learning-rate',str(a.learning_rate)],check=True)
            r=json.loads((run/'report.json').read_text(encoding='utf8'))
            if not r['completed']:raise ValueError('Training report incomplete')
            mark('complete',selected=r['selected'])
        except Exception as e:
            mark('failed',error_type=type(e).__name__,message=str(e)[:400]);raise
if __name__=='__main__':main()
