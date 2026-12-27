import base64
import hashlib
import math
from functools import lru_cache
import json
import logging
import os
import time
import secrets
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path
from ml.private_paths import real_weights_path,real_results_path

from backend import store
from ml.audio import SR, wav, decode, clean, analyze, harmonic, match_duration

pool = ThreadPoolExecutor(1)
jobs = {}
lock = Lock()
MODELS = Path(os.getenv('SWAR_MODELS',store.ROOT/'models'))
RESULTS = store.ROOT/'results'
DIRECT = ('baseline','conformer','proposed')
EXPERIMENTAL = tuple(m+'_exp' for m in DIRECT)
RESIDUAL_EXPERIMENTAL = tuple(m+'_residual_exp' for m in DIRECT)


@lru_cache(maxsize=12)
def checkpoint_digest(path, mtime, size):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def validated_checkpoint(mode):
    if os.getenv('SWAR_ENABLE_REAL_MODELS')!='1':return False
    checkpoint=real_weights_path()/f'{mode}.pt'
    report=real_results_path()/mode/'metrics.json'
    if not checkpoint.is_file() or not report.is_file():
        return False
    try:
        metrics=json.loads(report.read_text(encoding='utf-8'))
        stat=checkpoint.stat()
        return (metrics.get('Evaluation')=='held-out-speakers'
                and metrics.get('Data domain','real-consented-pair')=='real-consented-pair'
                and metrics.get('Utterances',0)>0 and metrics.get('Speakers',0)>0
                and all(isinstance(metrics.get(k),(int,float)) and math.isfinite(metrics[k]) for k in ('WER','CER','Speaker cosine'))
                and metrics.get('Checkpoint SHA256')==checkpoint_digest(str(checkpoint),stat.st_mtime_ns,stat.st_size))
    except (OSError,ValueError,TypeError):
        return False


def validated_synthetic_checkpoint(mode):
    folder=RESULTS/(mode+'-synthetic')
    checkpoint=folder/'best.pt'
    report=folder/'metrics.json'
    if not checkpoint.is_file() or not report.is_file():return False
    try:
        metrics=json.loads(report.read_text(encoding='utf-8'))
        stat=checkpoint.stat()
        return (metrics.get('Evaluation')=='synthetic-held-out-speakers'
                and metrics.get('Data domain')=='synthetic-pseudowhisper'
                and metrics.get('Utterances',0)>0 and metrics.get('Speakers',0)>0
                and all(isinstance(metrics.get(k),(int,float)) and math.isfinite(metrics[k]) for k in ('WER','CER','Speaker cosine'))
                and metrics.get('Checkpoint SHA256')==checkpoint_digest(str(checkpoint),stat.st_mtime_ns,stat.st_size))
    except (OSError,ValueError,TypeError):
        return False


def validated_residual_checkpoint(mode):
    folder=RESULTS/(mode+'-residual-synthetic')
    checkpoint=folder/'best.pt'
    report=folder/'metrics.json'
    incumbent=RESULTS/(mode+'-synthetic')/'metrics.json'
    if not all(p.is_file() for p in (checkpoint,report,incumbent)):
        return False
    try:
        m=json.loads(report.read_text(encoding='utf-8'))
        old=json.loads(incumbent.read_text(encoding='utf-8'))
        stat=checkpoint.stat()
        return (m.get('Evaluation')=='synthetic-held-out-speakers'
                and m.get('Data domain')=='synthetic-pseudowhisper'
                and m.get('model')=='residual-'+mode
                and m.get('Validation selected') is True
                and m.get('Utterances')==old.get('Utterances')==31
                and m.get('Speakers')==old.get('Speakers')==13
                and m.get('Dataset SHA256')==old.get('Dataset SHA256')
                and all(isinstance(m.get(k),(int,float)) and math.isfinite(m[k]) for k in ('WER','CER','Speaker cosine'))
                and 0<=m['WER']<old['WER']
                and m.get('Checkpoint SHA256')==checkpoint_digest(str(checkpoint),stat.st_mtime_ns,stat.st_size))
    except (OSError,KeyError,ValueError,TypeError):
        return False


def available():
    import importlib.util as util
    neural = all(util.find_spec(m) for m in ('torch','transformers','torchaudio','speechbrain','librosa'))
    def has(*names):
        return all((MODELS/n/'.ready').exists() for n in names)
    return {'dsp':True,
            'asr':bool(util.find_spec('faster_whisper') and has('asr')),
            'tts_en':bool(neural and has('tts_en')),
            'regen':bool(neural and util.find_spec('faster_whisper') and has('asr','tts')),
            **{m:neural and validated_checkpoint(m) and has('hifigan')
               and (m!='proposed' or has('wavlm','ecapa')) for m in DIRECT},
            **{m+'_exp':neural and not (RESULTS/'training-active.lock').exists() and validated_synthetic_checkpoint(m) and has('hifigan')
               and (m!='proposed' or has('wavlm','ecapa')) for m in DIRECT},
            **{m+'_residual_exp':neural and not (RESULTS/'training-active.lock').exists() and validated_residual_checkpoint(m) and has('hifigan')
               and (m!='proposed' or has('wavlm','ecapa')) for m in DIRECT}}


def device():
    try:
        import torch
        if torch.cuda.is_available():
            return f'{torch.cuda.get_device_name()} / {torch.cuda.mem_get_info()[0]//2**20} MiB free'
    except (ImportError,OSError):
        pass
    return 'CPU'


def b64(data):
    return base64.b64encode(data).decode()


def unpack(data):
    if not isinstance(data,str) or len(data)>16_000_000:
        raise ValueError('Invalid audio payload')
    return base64.b64decode(data,validate=True)


def run(key,raw,method,denoise,save,keep_duration=True,corrected=None,careful=True,review_only=False):
    job = jobs[key]
    start = time.perf_counter()
    try:
        job.update(stage='Preprocessing')
        original=decode(raw) if raw is not None else None
        original_seconds=len(original)/SR if original is not None else 0
        warning='';transcript=''
        if method=='regen':
            job.update(stage='Recognizing / synthesizing')
            from ml.predict import regenerate_local
            # Gain-only full recording preserves weak consonants and all pauses.
            x=clean(original,False,trim=False) if original is not None else None
            y,rate,transcript,warning=regenerate_local(x,corrected,careful,review_only,keep_duration,original_seconds)
            if y is None:
                job.update(stage='Done',transcript=transcript,warning=warning,seconds=round(time.perf_counter()-start,3))
                return
        else:
            if original is None:raise ValueError('Upload audio first.')
            # The learned mappers were trained on trimmed signals; preserve their
            # input distribution, then match duration without cutting words.
            x=clean(original,denoise,trim=not(method=='dsp' and keep_duration))
            job.update(stage='Synthesizing')
            if method=='dsp':y,rate=harmonic(x),SR
            else:
                from ml.predict import predict
                y,rate,transcript=predict(x,method)
        result_seconds=len(y)/rate
        if method=='regen' and keep_duration and original_seconds>0 and not .75<=result_seconds/original_seconds<=1.35:
            warning=(warning+' Kept natural pace because matching this duration would distort the voice.').strip()
        elif keep_duration and original_seconds>0 and abs(result_seconds-original_seconds)>1/rate:
            y=match_duration(y,rate,original_seconds)
            factor=result_seconds/original_seconds
            note=(f"Duration matched without cutting the tail. Speech tempo is {factor:.2f}x faster; turn off duration matching for natural pace." if factor>1.15 else "Duration matched with pitch-preserving tempo adjustment. Verify the transcript.")
            warning=(warning+' ' if warning else '')+note
        result=wav(y,rate)
        elapsed=round(time.perf_counter()-start,3)
        if save and original is not None:
            store.remember(key,method,transcript,elapsed,wav(original),result)
        job.update(output=b64(result),rate=rate,seconds=elapsed,transcript=transcript,warning=warning,stage='Done')
    except Exception as e:
        logging.exception('Inference failure')
        job.update(stage='Error',error=str(e) if isinstance(e,ValueError) else 'Inference failed. Check installed models and server log.')
    finally:
        job['expires']=time.time()+300


def prune():
    with lock:
        for key in list(jobs):
            if jobs[key].get('expires',float('inf')) < time.time():
                jobs.pop(key)


def dispatch(verb,path,q,d):
    prune()
    if verb=='GET':
        if path=='health':
            return {'ok':True}
        if path=='models':
            return available()
        if path=='system/status':
            return {'device':device(),'models':available()}
        if path=='dataset/statistics':
            return store.stats(q.get('speaker',''))
        if path=='dataset/sentence':
            return list(store.PROMPTS.values())[int(q.get('index',0))%len(store.PROMPTS)]
        if path=='dataset/export':
            ext=q.get('format','zip')
            if ext not in ('zip','csv','json','training-json'):
                raise ValueError('Unknown format')
            return store.export(ext),('SwarAI-private-paired-recordings-local.json' if ext=='training-json' else 'dataset.'+ext)
        if path.startswith('model/'):
            if path not in ('model/metrics','model/training-history'):
                raise KeyError()
            result={m:json.loads(f.read_text()) for m in (*DIRECT,'regen','dsp','gain','whisper')
                    if validated_checkpoint(m) and (f:=real_results_path()/m/(path.split('/')[1]+'.json')).is_file()}
            result.update({m+'_exp':json.loads(f.read_text()) for m in DIRECT
                          if (f:=RESULTS/(m+'-synthetic')/(path.split('/')[1]+'.json')).is_file()})
            result.update({m+'_residual_exp':json.loads(f.read_text()) for m in DIRECT
                          if (f:=RESULTS/(m+'-residual-synthetic')/(path.split('/')[1]+'.json')).is_file()})
            return result
        if path.startswith('jobs/'):
            with lock:
                return jobs[path.split('/')[1]].copy()
        if path=='history':
            with store.db() as c:
                return [dict(r) for r in c.execute('SELECT id,created,method,transcript,seconds FROM history ORDER BY created DESC')]
        if path.startswith('audio/'):
            with store.db() as c:
                r=c.execute('SELECT input,output FROM history WHERE id=?',(path.split('/')[1],)).fetchone()
                if r is None:
                    raise KeyError()
                kind='input' if q.get('kind')=='input' else 'output'
                return (store.HOME/r[kind]).read_bytes(),kind+'.wav'
    if verb=='DELETE':
        if path.startswith('history/') or path.startswith('dataset/speaker/'):
            return store.remove(path.split('/')[-1],path.startswith('dataset'))
        if path.startswith('jobs/'):
            with lock:
                if 'expires' not in jobs[path.split('/')[1]]:
                    raise ValueError('Job still active')
                jobs.pop(path.split('/')[1])
            return {'ok':True}
    if verb=='POST':
        if path=='dataset/speaker':
            return store.register(d.get('consent'))
        if path=='dataset/save-pair':
            return store.save_pair(d['speaker'],d['sentence'],d['condition'],
                                   {k:unpack(d[k]) for k in ('normal','whisper')})
        if path.startswith('audio/'):
            if path=='audio/convert':
                method=d.get('method')
                if method not in (*DIRECT,*EXPERIMENTAL,*RESIDUAL_EXPERIMENTAL,'regen','dsp') or not available()[method]:
                    raise ValueError('Model unavailable. Install its weights first.')
                corrected=d.get('transcript')
                review_only=d.get('reviewOnly') is True
                if method!='regen' and (corrected or review_only):raise ValueError('Transcript review is available for ASR + TTS only.')
                raw=unpack(d['audio']) if d.get('audio') else None
                if raw is None and (method!='regen' or not corrected or review_only):raise ValueError('Upload audio first.')
                with lock:
                    if len(jobs)>=32 or sum('expires' not in v for v in jobs.values())>=4:
                        raise ValueError('Queue full. Retry shortly.')
                    key=secrets.token_hex(16)
                    jobs[key]={'stage':'Queued'}
                    pool.submit(run,key,raw,method,d.get('denoise',True),d.get('save') is True,d.get('keepDuration',True),corrected,d.get('careful',True),review_only)
                    return {'id':key}
            raw=unpack(d.get('audio'))
            x=decode(raw)
            if path in ('audio/upload','audio/record','audio/preprocess'):
                return {'audio':b64(wav(clean(x) if path.endswith('preprocess') else x)), 'rate':SR}
            if path=='audio/analyze':
                return analyze(x)
            if path=='audio/transcribe':
                if not available()['asr']:
                    raise ValueError('Install Hindi recognition weights first.')
                from ml.predict import recognize
                return {'text':pool.submit(recognize,clean(x)).result()}
    raise KeyError(path)
