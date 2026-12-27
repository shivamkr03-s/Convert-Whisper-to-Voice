"""Private academic-only, validation-only screen of an independent compact Hindi recognizer."""
import argparse, hashlib, json, subprocess, time, unicodedata
from pathlib import Path
from filelock import FileLock
import torch
from jiwer import wer, cer
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from ml.features import read_rows
from ml.audio import decode, clean
from ml.speech_quality import condition_hindi_whisper

MODEL='kapturecx/Kalam-tiny'
REV='6932fa80184fb654d9f7936d30da4df04d7a949e'
SHA='c7a8f5ad7175d586eea1593639fcecf66b7210fa06df99a1d8cec9533539416a'
SIZE=151061672
DATA_SHA='995afc9759e93d5fc4499c10df801e5e9798022c36090c3abb9dd21d9eff6748'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):
    return ' '.join(''.join(c if unicodedata.category(c)[0] in 'LMN' or c.isspace() else ' ' for c in unicodedata.normalize('NFC',s).casefold()).split())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    data,modeldir,run=(x.resolve() for x in (a.dataset,a.model,a.run))
    if any('onedrive' in str(x).casefold() for x in (data,modeldir,run)) or run.exists():raise ValueError('Fresh private, non-synced run required')
    if digest(data/'metadata.csv')!=DATA_SHA:raise ValueError('Dataset changed')
    run.parent.mkdir(parents=True,exist_ok=True)
    status=run.parent/(run.name+'-status.json')
    def mark(stage,**kw):
        t=status.with_suffix('.tmp');t.write_text(json.dumps({'stage':stage,'updated_unix':time.time(),**kw},indent=2),encoding='utf8');t.replace(status);print('STAGE',stage,flush=True)
    with FileLock(str(run.parent/(run.name+'.lock')),timeout=0):
        try:
            from huggingface_hub import snapshot_download
            mark('downloading');modeldir.mkdir(parents=True,exist_ok=True)
            target=modeldir/'model.safetensors';part=modeldir/'model.safetensors.part'
            snapshot_download(repo_id=MODEL,revision=REV,local_dir=modeldir,allow_patterns=['*.json','merges.txt','README.md'],max_workers=4)
            if not target.exists():
                for _ in range(4):
                    if part.exists() and part.stat().st_size==SIZE:break
                    if part.exists() and part.stat().st_size>SIZE:raise ValueError('Unexpected partial length')
                    res=subprocess.run(['curl.exe','-L','--fail','--silent','--show-error','--max-time','720','--speed-limit','1024','--speed-time','45','-C','-','-o',str(part),f'https://huggingface.co/{MODEL}/resolve/{REV}/model.safetensors?download=true'])
                    print('MODEL BYTES',part.stat().st_size if part.exists() else 0,'return',res.returncode,flush=True)
                    if part.exists() and part.stat().st_size==SIZE:break
                    time.sleep(3)
                if not part.exists() or part.stat().st_size!=SIZE or digest(part)!=SHA:raise ValueError('Model download incomplete or invalid')
                part.rename(target)
            if target.stat().st_size!=SIZE or digest(target)!=SHA:raise ValueError('Model hash mismatch')
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            mark('evaluating');run.mkdir()
            rows=[r for r in read_rows(data,synthetic=True) if r['split']=='validation']
            if len(rows)!=32 or len({r['speaker'] for r in rows})!=13:raise ValueError('Unexpected validation split')
            proc=WhisperProcessor.from_pretrained(str(modeldir),local_files_only=True)
            model=WhisperForConditionalGeneration.from_pretrained(str(modeldir),local_files_only=True,use_safetensors=True,attn_implementation='sdpa').to('cuda').eval()
            report={'domain':'synthetic validation only; no held-out or genuine claim','model':MODEL,'revision':REV,'sha256':SHA,'license':'CC BY-NC 4.0; academic evaluation only','device':torch.cuda.get_device_name(0),'dataset_sha256':DATA_SHA,'utterances':len(rows),'speakers':13,'comparisons':{},'completed':False}
            def write():
                t=run/'report.tmp';t.write_text(json.dumps(report,indent=2),encoding='utf8');t.replace(run/'report.json')
            write()
            with torch.inference_mode():
                for mode in ('pseudo_whisper','normal_speech'):
                    refs=[];hyp=[];start=time.monotonic()
                    for i,r in enumerate(rows):
                        kind='whisper' if mode=='pseudo_whisper' else 'normal'
                        x=clean(decode(Path(r[kind]).read_bytes()),False,trim=False)
                        if mode=='pseudo_whisper':x=condition_hindi_whisper(x)
                        batch=proc.feature_extractor(x,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
                        with torch.autocast('cuda',dtype=torch.float16):
                            ids=model.generate(input_features=batch.input_features.to('cuda'),attention_mask=batch.attention_mask.to('cuda'),language='hi',task='transcribe',return_timestamps=False,num_beams=4,max_new_tokens=110)
                        refs.append(norm(r['transcript']));hyp.append(norm(proc.tokenizer.batch_decode(ids,skip_special_tokens=True)[0]))
                        if (i+1)%8==0:print(mode,i+1,'/32',flush=True)
                    metrics={'WER':wer(refs,hyp),'CER':cer(refs,hyp),'seconds':round(time.monotonic()-start,2),'utterances':len(rows)}
                    report['comparisons'][mode]=metrics;write();print(mode,json.dumps(metrics),flush=True)
            report['completed']=True;write();mark('complete')
        except Exception as e:mark('failed',error_type=type(e).__name__,message=str(e)[:300]);raise
if __name__=='__main__':main()
