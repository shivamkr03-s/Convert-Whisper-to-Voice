"""Expand only training data; freeze original validation/test recordings and speakers."""
import argparse,csv,hashlib,json,shutil,time,urllib.parse,urllib.request,urllib.error
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import lfilter
from scripts import generate_synthetic_hindi as gen

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--additional',type=int,default=240)
    args=p.parse_args()
    base,out=args.base.resolve(),args.output.resolve()
    if base==out or out.is_relative_to(base) or 'onedrive' in str(out).casefold():
        raise ValueError('Use a distinct non-synced output directory')
    if not 20<=args.additional<=1500:raise ValueError('Choose 20 to 1500 additional training pairs')
    metadata=base/'metadata.csv'
    frozen_hash=hashlib.sha256(metadata.read_bytes()).hexdigest()
    rows=list(csv.DictReader(metadata.open(encoding='utf-8-sig')))
    if len(rows)!=160 or frozen_hash!='410818a3a53407626e12cd05bf6b48eda87b4da22084073a4986f7df78fdb473':
        raise ValueError('Original dataset signature mismatch')
    blocked={r['speaker'] for r in rows if r['split']!='train'}
    frozen_ids={r['sentence_id'] for r in rows};ids=frozen_ids.copy()
    texts={r['transcript'] for r in rows};source_hashes={r['source_sha256'] for r in rows}
    gen.sha=json.loads(gen.fetch('https://huggingface.co/api/datasets/'+gen.SOURCE))['sha']
    if gen.sha!=gen.PIN:raise ValueError('Source revision changed; stop rather than mix provenance')
    gen.OUT=out;out.mkdir(parents=True,exist_ok=True)
    for part in ('normal','whisper'):(out/part).mkdir(exist_ok=True)
    for r in rows:
        if r['data_kind']!=gen.KIND or r['license']!='CC BY 4.0' or r['source_revision']!=gen.PIN:
            raise ValueError('Original provenance mismatch')
        for k in ('normal','whisper'):
            orig=(base/r[k]).resolve();dest=(out/r[k]).resolve()
            if not orig.is_relative_to(base) or not dest.is_relative_to(out):raise ValueError('Invalid audio path')
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).digest()!=hashlib.sha256(orig.read_bytes()).digest():
                    raise ValueError('Original frozen audio differs in output')
            else:shutil.copy2(orig,dest)
    journal=out/'additions.jsonl'
    additions=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    for r in additions:
        if r['speaker'] in blocked or r['split']!='train' or r['source_revision']!=gen.PIN or r['sentence_id'] in ids or r['transcript'] in texts or r['source_sha256'] in source_hashes:
            raise ValueError('Invalid or duplicate training journal entry')
        for k in ('normal','whisper'):
            dest=(out/r[k]).resolve()
            if not dest.is_relative_to(out) or not dest.is_file():raise ValueError('Incomplete training pair')
        ids.add(r['sentence_id']);texts.add(r['transcript']);source_hashes.add(r['source_sha256'])
    if len(additions)>args.additional:raise ValueError('Existing expansion larger than requested; preserve it')
    counts=Counter(r['speaker'] for r in rows+additions)
    # Additional variation only for new training inputs, never frozen eval.
    original=gen.pseudowhisper
    def varied(x,rng):
        y=original(x,rng).astype(np.float64)
        # Modest spectral tilt, slowly varying gain, and band-limited mic noise.
        y=lfilter([1,-rng.uniform(.0,.28)],[1],y)
        phase=rng.uniform(0,2*np.pi)
        y*=1+rng.uniform(.0,.18)*np.sin(np.arange(len(y))/gen.SR*rng.uniform(.25,1.2)*2*np.pi+phase)
        noise=lfilter([1,-.3],[1,-.15],rng.normal(size=len(y)))
        noise*=np.sqrt(np.mean(y*y))*10**(-rng.uniform(22,38)/20)/(np.std(noise)+1e-9)
        return np.clip(y+noise,-.95,.95).astype(np.float32)
    gen.pseudowhisper=varied
    print('Frozen validation/test: ',Counter(r['split'] for r in rows),flush=True)
    def metadata_page(off):
        q=urllib.parse.urlencode(dict(dataset=gen.SOURCE,config='default',split='train',offset=off,length=50))
        url='https://datasets-server.huggingface.co/rows?'+q
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SwarAI-academic-research/1.0'}),timeout=20) as response:
                raw=response.read(16_000_001)
            if len(raw)>16_000_000:raise ValueError('metadata size limit')
            return off,json.loads(raw)['rows']
        except urllib.error.HTTPError as e:
            # A 422 parquet scan-size limit cannot be fixed by repeated requests.
            if e.code==429:time.sleep(15)
            print('Page unavailable',off,e.code,flush=True);return off,[]
        except Exception as e:
            print('Page unavailable',off,type(e).__name__,flush=True);return off,[]
    def ordered_pages():
        # Small bounded prefetch; keep deterministic order and avoid retrying a failed 422.
        offsets=list(range(3000,26300,150))+list(range(0,3000,50))+list(range(3050,26300,150))
        with ThreadPoolExecutor(max_workers=3) as prefetch:
            for i in range(0,len(offsets),3):
                yield from prefetch.map(metadata_page,offsets[i:i+3])
    with journal.open('a',encoding='utf8') as f, ThreadPoolExecutor(max_workers=6) as pool:
        for off,entries in ordered_pages():
            if len(additions)>=args.additional:break
            cand=[];anticipated=counts.copy();pending=set()
            for e in entries:
                r=e['row'];idx=e['row_idx'];text=str(r.get('normalized') or r.get('text') or '').strip()
                if f'iv-r-{idx:06d}' in ids or text in texts or text in pending or not any('\u0900'<=q<='\u097f' for q in text) or not r.get('speaker_id') or not r.get('audio'):continue
                if not 1.5<=float(r.get('duration',0))<=7:continue
                sp='iv-r-'+hashlib.sha256(str(r['speaker_id']).encode()).hexdigest()[:16]
                if sp in blocked or anticipated[sp]>=12:continue
                url=r['audio'][0]['src']
                if urllib.parse.urlparse(url).hostname!='datasets-server.huggingface.co':continue
                cand.append((idx,sp,text,url));anticipated[sp]+=1;pending.add(text)
                if len(additions)+len(cand)>=args.additional:break
            for row in pool.map(gen.process,cand):
                if row is None or row['source_sha256'] in source_hashes:continue
                row['split']='train'
                additions.append(row);ids.add(row['sentence_id']);texts.add(row['transcript']);source_hashes.add(row['source_sha256']);counts[row['speaker']]+=1
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                if len(additions)%10==0:print('NEW TRAIN PAIRS',len(additions),'of',args.additional,flush=True)
    if len(additions)!=args.additional:raise ValueError('Expansion incomplete; resume safely using journal')
    allrows=rows+additions
    with (out/'metadata.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(allrows)
    split_counts=Counter(r['split'] for r in allrows)
    summary={'kind':gen.KIND,'source':gen.SOURCE,'upstream':gen.UPSTREAM,'license':'CC BY 4.0','source_revision':gen.PIN,'frozen_base_sha256':frozen_hash,'expanded_sha256':hashlib.sha256((out/'metadata.csv').read_bytes()).hexdigest(),'pairs':len(allrows),'additional_train_pairs':len(additions),'split_counts':dict(split_counts),'split_speakers':{part:len({r['speaker'] for r in allrows if r['split']==part}) for part in split_counts},'normal_hours':round(sum(float(r['duration']) for r in allrows)/3600,4),'method':'LPC noise excitation plus small training-only spectral/gain/mic-noise variations; frozen validation/test unchanged','disclaimer':'All whisper inputs are synthetic; no authentic human Hindi whispers are included.'}
    (out/'provenance.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('EXPANSION_READY',json.dumps(summary),flush=True)

if __name__=='__main__':main()
