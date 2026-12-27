"""Check recognition and waveform safety using only the licensed synthetic test split."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from jiwer import wer,cer
from ml import predict as models
from ml.audio import decode,clean,wav,SR
from ml.features import read_rows,DEVICE
from scripts.compare_asr_decode import norm

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    manifest=json.loads(Path('research_checkpoints/manifest.json').read_text())
    if hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest()!=manifest['dataset_sha256']:
        raise ValueError('Expected frozen synthetic pilot only')
    rows=[r for r in read_rows(args.data,synthetic=True) if r['split']=='test']
    xs=[clean(decode(Path(r['whisper']).read_bytes()),False,trim=False) for r in rows]
    refs=[norm(r['transcript']) for r in rows]
    result={'device':DEVICE,'domain':'synthetic-pseudowhisper','clips':len(rows),'speakers':len(set(r['speaker'] for r in rows))}
    if DEVICE=='cuda':
        result['gpu']=torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    for careful in (False,True):
        labels=[];times=[];warnings=0
        for x in xs:
            start=time.perf_counter()
            try:
                text,note=models.recognize_interactive(x,careful)
            except ValueError:
                text,note='','missing'
            labels.append(norm(text));times.append(time.perf_counter()-start)
            warnings+=bool(note)
        result['adaptive' if careful else 'fast']=dict(wer=wer(refs,labels),cer=cer(refs,labels),first=times[0],
            median=float(np.median(times[1:])),seconds=sum(times),reviewed=warnings,
            empty=labels.count(''),final_word_mismatches=sum(a.split()[-1:]!=b.split()[-1:] for a,b in zip(refs,labels)))
        print(result,flush=True)
    result['gpu_asr_fallback']=models._gpu_asr_failed
    def record(key,y,rate,dt):
        assert np.isfinite(y).all() and y.std()>1e-6
        result[key]=dict(rate=rate,seconds=len(y)/rate,peak=float(abs(y).max()),clips=int(np.sum(abs(y)>=1)),
                         inference_s=dt,tail_100ms_rms=float(np.sqrt(np.mean(y[-rate//10:]**2))))
        (args.out/(key+'.wav')).write_bytes(wav(y,rate))
    record('input',xs[0],SR,0)
    for mode in ('baseline','conformer','proposed'):
        start=time.perf_counter()
        y,rate,_=models.predict(xs[0],mode+'_residual_exp')
        record(mode,y,rate,time.perf_counter()-start)
    for key,text in [('hindi','आज मौसम बहुत अच्छा है।'),('mixed','मेरा कोड AI ५७ है।')]:
        torch.manual_seed(19)
        start=time.perf_counter()
        y,rate,_,_=models.regenerate_local(None,corrected=text,keep_duration=False)
        record(key,y,rate,time.perf_counter()-start)
        if key=='hindi':
            said=norm(models.recognize_interactive(y,True)[0])
            result[key].update(ordinary_tts_wer=wer(norm(text),said),ordinary_tts_cer=cer(norm(text),said))
    if DEVICE=='cuda':
        result['peak_torch_mib']=torch.cuda.max_memory_allocated()/2**20
    (args.out/'report.json').write_text(json.dumps(result,indent=2))
    print('Completed',flush=True)
if __name__=='__main__': main()
