from pathlib import Path
import argparse, csv, hashlib, json, wave
from collections import Counter
import numpy as np
from scipy.io import wavfile
def periodicity(x):
    # Windowed normalized autocorrelation peak at plausible pitch lags; proxy, not F0 or perceived quality.
    x=x.astype(np.float64); vals=[]
    for offset in range(0,len(x)-640,640):
        z=x[offset:offset+640];z=z-z.mean()
        if np.sqrt(np.mean(z*z))<.01:continue
        a=np.correlate(z,z,mode="full")[639:]
        vals.append(float(np.max(a[40:229])/(a[0]+1e-9)))
    return float(np.median(vals)) if vals else 0
def main():
    parser=argparse.ArgumentParser(description='Audit a licensed synthetic Hindi dataset; no recording upload')
    parser.add_argument('--data',type=Path,required=True)
    args=parser.parse_args();data=args.data.resolve()
    rows=list(csv.DictReader((data/'metadata.csv').open(encoding='utf8')))
    splits={};hashes=set();counts=Counter();ratios=[];durations=[];periodic_n=[];periodic_w=[]
    for r in rows:
        assert r["data_kind"]=="synthetic-pseudowhisper" and r["consent"]=="public-license"
        assert r["license"]=="CC BY 4.0" and len(r["source_sha256"])==64
        assert splits.setdefault(r["speaker"],r["split"])==r["split"]
        clips=[]
        for k in ("normal","whisper"):
            p=(data/r[k]).resolve()
            assert p.is_relative_to(data) and p.is_file()
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            assert digest not in hashes;hashes.add(digest)
            with wave.open(str(p)) as f:
                assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
            rate,x=wavfile.read(p);x=x.astype(np.float64)/32768
            assert np.std(x)>.00025 and np.max(np.abs(x))<.99
            clips.append(x)
        a,b=clips
        assert len(a)==len(b)
        durations.append(len(a)/16000)
        ratios.append(float(np.std(b)/np.std(a)))
        periodic_n.append(periodicity(a));periodic_w.append(periodicity(b))
        counts[r["split"]]+=1
    audit={"pairs":len(rows),"unique_audio_files":len(hashes),"speaker_disjoint":True,
           "split_pairs":dict(counts),"split_speakers":dict(Counter(splits.values())),
           "normal_total_seconds":round(sum(durations),2),
           "median_whisper_to_normal_rms_ratio":round(float(np.median(ratios)),3),
           "median_normal_periodicity_proxy":round(float(np.median(periodic_n)),3),
           "median_synthetic_periodicity_proxy":round(float(np.median(periodic_w)),3),
           "limitations":"Signal-level data audit only; not real whisper speech or quality validation."}
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
