"""Resumable official Windows CUDA wheel installer for SwarAI (Python 3.11).
Downloads only PyTorch's published wheel. Verifies exact byte length and official SHA256 before pip.
"""
import concurrent.futures as cf, hashlib, os, re, subprocess, sys, time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
NAME='torch-2.6.0+cu124-cp311-cp311-win_amd64.whl'
URL='https://download-r2.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp311-cp311-win_amd64.whl'
SIZE=2532350702
SHA='6a1fb2714e9323f11edb6e8abf7aad5f79e45ad25c081cde87681a18d99c29eb'
CHUNK=16*1024*1024
CACHE=REPO/'.venv/cuda-wheel-cache'
def fetch(i):
    start=i*CHUNK; end=min(SIZE-1,start+CHUNK-1); expected=end-start+1
    path=CACHE/f'{i:04d}.part'
    if path.is_file() and path.stat().st_size==expected: return path
    tmp=path.with_suffix('.partial'); headers=path.with_suffix('.headers')
    for attempt in range(4):
        try:
            subprocess.run(['curl.exe','--location','--range',f'{start}-{end}','--max-time','600','--silent','--show-error','--dump-header',str(headers),'--output',str(tmp),URL],check=True)
            h=headers.read_text(errors='replace')
            matches=re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$',h)
            if not matches or tuple(map(int,matches[-1]))!=(start,end,SIZE) or tmp.stat().st_size!=expected:
                raise RuntimeError('Range size/header mismatch')
            tmp.replace(path)
            print(f'Wheel range {i+1}/{(SIZE+CHUNK-1)//CHUNK} verified',flush=True)
            return path
        except (OSError,subprocess.SubprocessError,RuntimeError) as e:
            print(f'Retry range {i+1}, attempt {attempt+1}: {e}',flush=True)
            time.sleep(4*(attempt+1))
    raise RuntimeError(f'Range {i+1} failed repeatedly; rerun to resume.')
def run():
    CACHE.mkdir(parents=True,exist_ok=True)
    wheel=CACHE/NAME
    def verified(p):
        if not p.is_file() or p.stat().st_size!=SIZE:return False
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==SHA
    if not verified(wheel):
        n=(SIZE+CHUNK-1)//CHUNK
        with cf.ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(fetch,range(n)))
        target=wheel.with_suffix('.assembling')
        digest=hashlib.sha256()
        with target.open('wb') as out:
            for i in range(n):
                with (CACHE/f'{i:04d}.part').open('rb') as inp:
                    while data:=inp.read(1024*1024):
                        out.write(data);digest.update(data)
        if target.stat().st_size!=SIZE or digest.hexdigest()!=SHA: raise RuntimeError('CUDA wheel SHA256/size mismatch: not installing.')
        target.replace(wheel)
    print('Official CUDA wheel SHA256 verified. Installing.',flush=True)
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check',str(wheel),'torchaudio==2.6.0','--index-url','https://download.pytorch.org/whl/cu124'],check=True,cwd=REPO)
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','-r','backend/requirements.txt'],check=True,cwd=REPO)
    subprocess.run([sys.executable,'-m','pip','check'],check=True,cwd=REPO)
    subprocess.run([sys.executable,'-c',"import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); x=torch.rand((512,512),device='cuda'); print('GPU calculation:',float((x@x).mean()))"],check=True,cwd=REPO)
    print('CUDA_ENVIRONMENT_VERIFIED',flush=True)
    subprocess.run([sys.executable,'-m','scripts.download','asr','tts','wavlm','ecapa','hifigan'],check=True,cwd=REPO)
    print('PRETRAINED_COMPONENT_DOWNLOADS_READY',flush=True)
if __name__=='__main__':run()
