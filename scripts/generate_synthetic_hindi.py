"""Reproducible synthetic-whisper pretraining from licensed Hindi normal speech."""
import argparse, csv, hashlib, io, json, math, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.io import wavfile
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter,resample_poly
SOURCE="SPRINGLab/IndicVoices-R_Hindi"
UPSTREAM="ai4bharat/indicvoices_r"
KIND="synthetic-pseudowhisper"
SR=16000
PIN="8f9913669e3505acd38b97fa38bd027f49afeeef"
OUT=None
sha=None
def fetch(u,limit=8_000_000):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"SwarAI-academic-research/1.0"}),timeout=40) as r:
                data=r.read(limit+1)
            if len(data)>limit:raise ValueError("download limit exceeded")
            return data
        except Exception:
            if attempt==2:raise
            time.sleep(1+attempt*2)
def page(offset,count=50):
    q=urllib.parse.urlencode(dict(dataset=SOURCE,config="default",split="train",offset=offset,length=count))
    return json.loads(fetch("https://datasets-server.huggingface.co/rows?"+q,16_000_000))["rows"]
def pseudowhisper(x,rng):
    frame=400;hop=160;order=18
    x=np.asarray(x,dtype=np.float64)
    padded=np.pad(x,(frame,frame));y=np.zeros_like(padded);wgt=np.zeros_like(padded);win=np.hanning(frame)
    for start in range(0,len(padded)-frame+1,hop):
        seg=padded[start:start+frame]
        rms=np.sqrt(np.mean(seg**2))
        if rms<1e-5:continue
        pre=lfilter([1,-.96],[1],seg)*win
        ac=np.correlate(pre,pre,mode="full")[frame-1:frame+order]
        ac[0]+=max(1e-8,ac[0]*1e-4)
        try:
            coef=solve_toeplitz((ac[:order],ac[:order]),-ac[1:order+1])*.96**np.arange(1,order+1)
            breath=lfilter([1.0],np.r_[1.0,coef],rng.normal(size=frame))
            breath=lfilter([1.0],[1,-.55],breath)
        except (ValueError,np.linalg.LinAlgError):breath=rng.normal(size=frame)
        if not np.isfinite(breath).all():breath=rng.normal(size=frame)
        breath*=rms/(np.sqrt(np.mean(breath**2))+1e-9)
        y[start:start+frame]+=breath*win;wgt[start:start+frame]+=win
    y=(y/np.maximum(wgt,1e-9))[frame:frame+len(x)]
    y=lfilter([1,-.82],[1],y)
    y*=rng.uniform(.25,.55)*max(1e-6,np.sqrt(np.mean(x*x)))/max(1e-8,np.sqrt(np.mean(y*y)))
    return np.clip(y,-.95,.95).astype(np.float32)
def process(candidate):
    idx,speaker,text,url=candidate
    try:
        raw=fetch(url,4_000_000)
        rate,data=wavfile.read(io.BytesIO(raw))
        x=data.astype(np.float32)
        if np.issubdtype(data.dtype,np.integer):x/=float(max(abs(np.iinfo(data.dtype).min),np.iinfo(data.dtype).max))
        if x.ndim==2:x=x.mean(1)
        g=math.gcd(rate,SR);x=resample_poly(x,SR//g,rate//g).astype(np.float32);x-=x.mean()
        if not 1.5<=len(x)/SR<=7.1 or not np.isfinite(x).all() or np.std(x)<.002:return None
        x*=.86/max(1e-6,float(np.max(abs(x))))
        y=pseudowhisper(x,np.random.default_rng(20270000+idx))
        if len(y)!=len(x) or not np.isfinite(y).all() or np.std(y)<.00025:return None
        stem=f"iv-r-{idx:06d}";a,b=f"normal/{stem}.wav",f"whisper/{stem}.wav"
        wavfile.write(OUT/a,SR,np.rint(np.clip(x,-1,1)*32767).astype(np.int16))
        wavfile.write(OUT/b,SR,np.rint(np.clip(y,-1,1)*32767).astype(np.int16))
        return dict(speaker=speaker,sentence_id=stem,transcript=text,condition=KIND,consent="public-license",data_kind=KIND,source=SOURCE,source_revision=sha,source_sha256=hashlib.sha256(raw).hexdigest(),license="CC BY 4.0",normal=a,whisper=b,duration=len(x)/SR)
    except Exception as e:
        print(f"Skipped {idx}: {type(e).__name__}",flush=True);return None
def main():
    global OUT,sha
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'dataset'/'pseudo-hindi')
    parser.add_argument('--count',type=int,default=160)
    args=parser.parse_args()
    N=args.count
    if N<100:raise ValueError('At least 100 pairs required for this pilot protocol')
    sha=json.loads(fetch('https://huggingface.co/api/datasets/'+SOURCE))['sha']
    if sha!=PIN:raise RuntimeError('Dataset server revision changed; use the archived pilot dataset or verify a new licensed revision separately')
    OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
    for d in ('normal','whisper'):(OUT/d).mkdir(exist_ok=True)
    journal=OUT/"collection.jsonl"
    result=[json.loads(line) for line in journal.read_text(encoding="utf8").splitlines()] if journal.exists() else []
    if any(r["source_revision"]!=sha for r in result):raise ValueError("Source changed")
    counts=Counter(r["speaker"] for r in result);texts={r["transcript"] for r in result};ids={r["sentence_id"] for r in result}
    with journal.open("a",encoding="utf8") as f, ThreadPoolExecutor(max_workers=4) as pool:
        for off in range(0,3000,50):
            if len(result)>=N:break
            try:entries=page(off)
            except Exception as e:print(f"Page {off}: {type(e).__name__}",flush=True);continue
            cand=[];c=counts.copy();pending=set()
            for e in entries:
                r=e["row"];idx=e["row_idx"];text=str(r.get("normalized") or r.get("text") or "").strip()
                if f"iv-r-{idx:06d}" in ids or text in texts or text in pending or not any("\u0900"<=q<="\u097f" for q in text) or not r.get("speaker_id") or not r.get("audio"):continue
                if not 1.5<=float(r.get("duration",0))<=7:continue
                sp="iv-r-"+hashlib.sha256(str(r["speaker_id"]).encode()).hexdigest()[:16]
                if c[sp]>=8:continue
                url=r["audio"][0]["src"]
                if urllib.parse.urlparse(url).hostname!="datasets-server.huggingface.co":continue
                cand.append((idx,sp,text,url));c[sp]+=1;pending.add(text)
                if len(result)+len(cand)>=N:break
            for row in pool.map(process,cand):
                if row is None:continue
                result.append(row);ids.add(row["sentence_id"]);counts[row["speaker"]]+=1;texts.add(row["transcript"]);f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
                if len(result)%10==0:print("Pairs",len(result),"source speakers",len(counts),flush=True)
    if len(result)!=N or len(counts)<5:raise ValueError("Insufficient source coverage; resume collection instead of publishing incomplete data")
    speakers=sorted(counts,key=lambda s:hashlib.sha256(s.encode()).hexdigest());held=max(1,len(speakers)//5)
    split={s:("test" if i<held else "validation" if i<2*held else "train") for i,s in enumerate(speakers)}
    for r in result:r["split"]=split[r["speaker"]]
    with (OUT/"metadata.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    summary=dict(kind=KIND,source=SOURCE,upstream=UPSTREAM,license="CC BY 4.0",source_revision=sha,pairs=len(result),speakers=len(speakers),split_counts=dict(Counter(r["split"] for r in result)),split_speakers=dict(Counter(split.values())),normal_hours=round(sum(r["duration"] for r in result)/3600,4),method="deterministic noise-excited LPC",disclaimer="Inputs are synthetic pseudo-whispers derived from real normal speech; not authentic human whispers.")
    (OUT/"provenance.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    (OUT/"README.md").write_text("""# SwarAI synthetic Hindi pilot dataset
    Normal speech from publicly accessible SPRINGLab/IndicVoices-R_Hindi, derived from AI4Bharat IndicVoices-R (license CC BY 4.0: https://creativecommons.org/licenses/by/4.0/). Attribution: https://huggingface.co/datasets/ai4bharat/indicvoices_r and https://huggingface.co/datasets/SPRINGLab/IndicVoices-R_Hindi. Pseudowhisper inputs created using noise-excited LPC spectral-envelope filtering and resampling to mono 16 kHz PCM. Inputs are simulations, not real whispered speech. Source speakers are pseudonymized and split without overlap. See metadata.csv and provenance.json for source revision, original audio hashes, labels and attribution. Only use synthetic evaluation as a simulation-domain pilot; collect real paired Hindi whispers for validation before making real-world or speaker-preservation claims.
    """,encoding="utf8")
    print("SYNTHETIC_DATASET_READY",json.dumps(summary),flush=True)

if __name__=='__main__':main()
