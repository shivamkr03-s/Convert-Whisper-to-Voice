"""Fetch the fixed Expresso English evaluation-only subset (CC BY-NC 4.0).
Never mix these rows into Hindi training; do not publish recordings or transcripts.
"""
import argparse,concurrent.futures,hashlib,io,json,unicodedata
from pathlib import Path
import numpy as np,requests,soundfile as sf

BASE='https://datasets-server.huggingface.co/filter'
REPO='ylacombe/expresso'
SPEAKERS=('ex01','ex02','ex03')
LICENSE='CC BY-NC 4.0'
SOURCE='https://speechbot.github.io/expresso/'

def norm(t):
    return ' '.join(unicodedata.normalize('NFC',t).casefold().split())

def get(speaker,style):
    q={'dataset':REPO,'config':'read','split':'train',
       'where':f'"style"=\'{style}\' AND "speaker_id"=\'{speaker}\'','length':20}
    r=requests.get(BASE,params=q,timeout=60);r.raise_for_status()
    return speaker,style,[x['row'] for x in r.json()['rows']]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='Private local non-synced directory')
    a=p.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():raise ValueError('Existing manifest: choose a new directory')
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:
        rows={(s,style):v for s,style,v in e.map(lambda p:get(*p),[(s,style) for s in SPEAKERS for style in ('whisper','default')])}
    matches=[]
    for speaker in SPEAKERS:
        normal={v['id'].split('_')[-1]:v for v in rows[speaker,'default']}
        chosen=[]
        for w in rows[speaker,'whisper']:
            idx=w['id'].split('_')[-1];n=normal.get(idx)
            if not n or norm(n['text'])!=norm(w['text']) or not norm(w['text']):continue
            chosen.append((speaker,idx,w,n))
            if len(chosen)==6:break
        if len(chosen)!=6:raise ValueError('Insufficient exact text-matched pairs')
        matches+=chosen
    def download(match):
        speaker,idx,w,n=match;files={}
        for key,value in [('whisper',w),('normal',n)]:
            url=value['audio'][0]['src']
            if not url.startswith('https://'):raise ValueError('Unexpected audio URL')
            r=requests.get(url,timeout=60);r.raise_for_status()
            x,sr=sf.read(io.BytesIO(r.content),dtype='float32',always_2d=False)
            if not(x.ndim==1 and sr>=16000 and .5<len(x)/sr<=30 and np.isfinite(x).all() and np.std(x)>.00001):
                raise ValueError('Invalid real speech clip')
            name=f'{speaker}_{idx}_{key}.wav'
            target=root/name
            if target.exists():raise FileExistsError(target)
            sf.write(target,x,sr,subtype='PCM_16')
            files[key]={'path':name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'seconds':len(x)/sr}
        return {'speaker':speaker,'sentence_id':idx,'transcript':w['text'],'language':'en','domain':'real-recorded-whisper',
            'source':REPO,'license':LICENSE,'split':'external-evaluation-only',**files}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:records=list(e.map(download,matches))
    manifest={'title':'Expresso real English cross-domain evaluation subset','source':SOURCE,'dataset':'https://huggingface.co/datasets/'+REPO,
        'license':LICENSE,'use':'private noncommercial research evaluation only; no training or redistribution','records':records}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Verified',len(records),'real English pairs from',len(SPEAKERS),'speakers')

if __name__=='__main__':main()
