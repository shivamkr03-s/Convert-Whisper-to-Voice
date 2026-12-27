"""Compare the fixed CPU and validation-selected CUDA recognizers on synthetic held-out audio."""
from pathlib import Path
import argparse,gc,json,os,time
import torch
from jiwer import wer,cer
from faster_whisper import WhisperModel
from ml.features import read_rows,WEIGHTS
from ml.audio import decode,clean
from ml.speech_quality import speech_spans,normalize_chunk

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    dll=None
    if os.name=='nt':
        lib=Path(torch.__file__).parent/'lib'
        dll=os.add_dll_directory(str(lib))
        os.environ['PATH']=str(lib)+os.pathsep+os.environ.get('PATH','')
    rows=[r for r in read_rows(args.dataset,synthetic=True) if r['split']=='test']
    if not rows:raise ValueError('No synthetic test partition')
    refs=[r['transcript'] for r in rows]
    audio=[clean(decode(Path(r['whisper']).read_bytes()),False,trim=False) for r in rows]
    out={'domain':'synthetic pseudowhisper','utterances':len(rows),'speakers':len({r['speaker'] for r in rows})}
    for name,device,compute,beam,chunked in [('prior_cpu','cpu','int8',4,True),('selected_gpu','cuda','float16',8,False)]:
        start=time.monotonic()
        model=WhisperModel(str(WEIGHTS/'asr'),device=device,compute_type=compute,local_files_only=True)
        hypotheses=[]
        for x in audio:
            pieces=[]
            for a,b in speech_spans(x,chunked):
                segments,_=model.transcribe(normalize_chunk(x[a:b]),language='hi',beam_size=beam,
                    task='transcribe',vad_filter=False,condition_on_previous_text=False)
                pieces.extend(s.text.strip() for s in segments)
            hypotheses.append(' '.join(pieces))
        out[name]={'WER':wer(refs,hypotheses),'CER':cer(refs,hypotheses),'seconds':round(time.monotonic()-start,2)}
        del model
        gc.collect()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
    if dll:dll.close()

if __name__=='__main__':
    main()
