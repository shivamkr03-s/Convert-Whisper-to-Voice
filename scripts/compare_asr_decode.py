"""Validation-select timestamp and conservative spectral preprocessing for local Hindi ASR."""
from pathlib import Path
import argparse,os,time,json,unicodedata,re
import numpy as np
import torch
from scipy.signal import butter,sosfilt
from faster_whisper import WhisperModel
from jiwer import wer,cer
from ml.features import read_rows,WEIGHTS
from ml.audio import decode,clean,SR
from ml.speech_quality import normalize_chunk,condition_hindi_whisper

def norm(s):
    return ' '.join(''.join(c if unicodedata.category(c)[0] in 'LMN' or c.isspace() else ' ' for c in unicodedata.normalize('NFC',s).casefold()).split())

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    lib=Path(torch.__file__).parent/'lib'
    dll=os.add_dll_directory(str(lib)) if os.name=='nt' else None
    if dll:os.environ['PATH']=str(lib)+os.pathsep+os.environ.get('PATH','')
    model=WhisperModel(str(WEIGHTS/'asr'),device='cuda',compute_type='float16',local_files_only=True)
    rows=read_rows(args.dataset,synthetic=True)
    groups={split:[r for r in rows if r['split']==split] for split in ('validation','test')}
    if not groups['validation'] or not groups['test']:raise ValueError('Validation and test must both be non-empty')
    audio={s:[clean(decode(Path(r['whisper']).read_bytes()),False,trim=False) for r in rows] for s,rows in groups.items()}
    configs=[
        ('incumbent',False,'none',8),
        ('no_timestamps',True,'none',8),
        ('presence_band',True,'presence',8),
        ('soft_tilt',True,'tilt',8),
        ('greedy_no_timestamps',True,'none',1),
    ]
    def prep(x,mode):
        if mode=='presence':
            filtered=sosfilt(butter(2,[110,6100],btype='bandpass',fs=SR,output='sos'),x)
            return normalize_chunk((.55*x+.45*filtered).astype(np.float32))
        if mode=='tilt':
            return condition_hindi_whisper(x)
        return normalize_chunk(x)
    def measure(split,conf):
        name,nt,mode,beam=conf; t=time.monotonic();texts=[]
        for x in audio[split]:
            segments,_=model.transcribe(prep(x,mode),language='hi',beam_size=beam,task='transcribe',vad_filter=False,condition_on_previous_text=False,without_timestamps=nt)
            texts.append(norm(' '.join(s.text.strip() for s in segments)))
        refs=[norm(r['transcript']) for r in groups[split]]
        result={'WER':wer(refs,texts),'CER':cer(refs,texts),'seconds':round(time.monotonic()-t,2)}
        print(split,name,json.dumps(result),flush=True)
        return result
    # Select on validation only; then compare incumbent and selected on test.
    val={c[0]:measure('validation',c) for c in configs}
    picked=min(configs,key=lambda c:(val[c[0]]['WER'],val[c[0]]['CER']))
    test={c[0]:measure('test',c) for c in [configs[0]]+([picked] if picked!=configs[0] else [])}
    out={'domain':'synthetic pseudowhisper only','validation_count':len(groups['validation']),'test_count':len(groups['test']),'configs':configs,'validation':val,'selected':picked[0],'test':test}
    args.output.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2),flush=True)
    if dll:dll.close()
if __name__=='__main__':run()
