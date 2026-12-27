"""Import consented private browser pair exports. No network and no pickle."""
import argparse, base64, csv, hashlib, io, json, re, wave
from pathlib import Path
from ml.private_paths import private_root,require_private_path

def decode(value):
    data=base64.b64decode(value,validate=True)
    with wave.open(io.BytesIO(data),'rb') as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,16000) or not .35<=w.getnframes()/16000<=30.05:
            raise ValueError('Invalid PCM WAV format or duration')
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('exports',nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    out=require_private_path(args.output or (private_root()/'manual-pairs'))
    if (out/'metadata.csv').exists(): raise ValueError('Choose a fresh output directory; do not overwrite the previous dataset')
    rows=[]; seen=set(); digests=set(); samples=[]
    for file in args.exports:
        data=json.loads(file.read_text(encoding='utf-8-sig'))
        if data.get('format')!='swarai-pairs-v1': raise ValueError('Unknown export format')
        for r in data['pairs']:
            speaker=str(r['speaker']); sid=str(r['sentence_id'])
            if r.get('consent') is not True or not re.fullmatch(r'[a-f0-9-]{36}',speaker) or not re.fullmatch(r'HI[0-9]{4}',sid): raise ValueError('Missing consent or invalid IDs')
            key=(speaker,sid)
            if key in seen: raise ValueError('Duplicate sentence for speaker')
            seen.add(key)
            row={'speaker':speaker,'sentence_id':sid,'transcript':str(r['transcript']).strip(),'condition':r.get('condition') if r.get('condition') in ('quiet','indoor','outdoor','other') else 'quiet','consent':'true'}
            if not row['transcript']: raise ValueError('Missing transcript')
            for kind in ('normal','whisper'):
                data=decode(r[kind]); digest=hashlib.sha256(data).hexdigest()
                if digest in digests: raise ValueError('Duplicate audio recording')
                digests.add(digest)
                rel=f'{speaker}/{sid}-{kind}.wav'
                row[kind]=rel;samples.append((rel,data))
            rows.append(row)
    keys=sorted({r['speaker'] for r in rows},key=lambda x:hashlib.sha256(x.encode()).digest())
    if not keys: raise ValueError('No pairs found')
    assignments={key:'train' for key in keys}
    if len(keys)>=3: assignments[keys[-2]]='validation'; assignments[keys[-1]]='test'
    for r in rows:r['split']=assignments[r['speaker']]
    out.mkdir(parents=True,exist_ok=True)
    for rel,data in samples:
        path=out/rel;path.parent.mkdir(exist_ok=True);path.write_bytes(data)
    fields=['speaker','sentence_id','transcript','condition','consent','normal','whisper','split']
    with (out/'metadata.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    print(f'Imported {len(rows)} pairs from {len(keys)} speakers to {out}.')
    print('Speaker-disjoint splits ready.' if len(keys)>=3 else 'Pilot only: collect at least three speakers before research evaluation.')

if __name__=='__main__': main()
