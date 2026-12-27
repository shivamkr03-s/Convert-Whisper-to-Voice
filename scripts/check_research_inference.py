"""End-to-end local API smoke test using one licensed held-out synthetic clip.
Not a quality benchmark; evaluation metrics and real-data validation stay separate.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import tempfile
import time
import wave
from pathlib import Path


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=['baseline','conformer','proposed','baseline_residual','conformer_residual','proposed_residual','regen'],default=['baseline','conformer','proposed'])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='swarairesearch-') as tmp:
        os.environ['SWAR_DATA']=tmp
        from fastapi.testclient import TestClient
        import numpy as np
        from backend.main import app
        from ml.features import read_rows
        rows=[r for r in read_rows(args.data,synthetic=True) if r['split']=='test']
        if not rows:raise RuntimeError('No held-out synthetic speech')
        raw=Path(rows[0]['whisper']).read_bytes()
        with wave.open(io.BytesIO(raw)) as original:
            original_duration=original.getnframes()/original.getframerate()
        results={}
        with TestClient(app) as client:
            available=client.get('/api/models').json()
            for mode in args.modes:
                method=mode if mode=='regen' else mode+'_exp'
                real_mode=mode.removesuffix('_residual')
                if mode!='regen':assert not available[real_mode],f'{mode}: synthetic model advertised as real'
                assert available[method],f'{mode}: method not available'
                request=client.post('/api/audio/convert',json={'audio':base64.b64encode(raw).decode(),'method':method,'denoise':True,'save':False,'keepDuration':True})
                request.raise_for_status();key=request.json()['id']
                deadline=time.monotonic()+300
                while time.monotonic()<deadline:
                    job=client.get('/api/jobs/'+key).json()
                    if job['stage'] in ('Done','Error'):break
                    time.sleep(.25)
                assert job['stage']=='Done',f'{mode}: {job}'
                data=base64.b64decode(job['output'],validate=True)
                with wave.open(io.BytesIO(data)) as w:
                    assert w.getnchannels()==1 and w.getsampwidth()==2
                    rate=w.getframerate();n=w.getnframes();x=np.frombuffer(w.readframes(n),dtype='<i2')
                assert n>0 and np.std(x)>0 and rate==job['rate']
                assert n/rate+1/rate>=original_duration,f'{mode}: output shortened'
                results[mode]={'status':'pass','method':method,'rate':rate,'samples':n,'duration_seconds':n/rate,'input_duration_seconds':original_duration,'seconds':job['seconds'],'output_sha256':hashlib.sha256(data).hexdigest(),'real_method_available':available[real_mode] if mode!='regen' else None}
                if mode=='regen':
                    from jiwer import wer,cer
                    results[mode].update(input_transcript_WER=wer(rows[0]['transcript'].strip(),job['transcript']),input_transcript_CER=cer(rows[0]['transcript'].strip(),job['transcript']))
                print(mode,results[mode],flush=True)
                client.delete('/api/jobs/'+key).raise_for_status()
            assert client.get('/api/history').json()==[],'Unexpected persistence of test audio'
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({'purpose':'local API validity smoke test only','input_domain':'synthetic-pseudowhisper','dataset_sha256':hashlib.sha256((args.data/'metadata.csv').read_bytes()).hexdigest(),'input_sha256':hashlib.sha256(raw).hexdigest(),'results':results},indent=2))


if __name__=='__main__':main()
