"""Local single-user repository. Keep the data directory outside synced projects."""
import csv
import base64
import uuid
import hashlib
import io
import json
import os
import secrets
import sqlite3
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import numpy as np
from ml.audio import wav, decode, SR

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv('SWAR_DATA', Path.home()/'.swarai'))
LOCK = RLock()
with (ROOT/'dataset/sentences.csv').open(encoding='utf-8-sig') as f:
    PROMPTS = {r['sentence_id']:r for r in csv.DictReader(f)}


@contextmanager
def db():
    with LOCK:
        HOME.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(HOME/'swar.db')
        con.row_factory = sqlite3.Row
        con.execute('pragma foreign_keys=on')
        try:
            with con:
                yield con
        finally:
            con.close()


def init():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS speaker(id TEXT PRIMARY KEY, consent_at INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS sentence(id TEXT PRIMARY KEY, transcript TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pair(speaker TEXT REFERENCES speaker ON DELETE CASCADE,
          sentence TEXT REFERENCES sentence, condition TEXT, created INTEGER, PRIMARY KEY(speaker,sentence));
        CREATE TABLE IF NOT EXISTS recording(speaker TEXT, sentence TEXT, kind TEXT,
          path TEXT UNIQUE, duration REAL, digest TEXT UNIQUE, PRIMARY KEY(speaker,sentence,kind),
          FOREIGN KEY(speaker,sentence) REFERENCES pair ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, created INTEGER,
          method TEXT, transcript TEXT, seconds REAL, input TEXT, output TEXT);
        CREATE INDEX IF NOT EXISTS date_idx ON history(created);
        """)
        c.executemany('INSERT OR IGNORE INTO sentence VALUES(?,?)',
                      [(k,v['transcript']) for k,v in PROMPTS.items()])


def register(consent):
    if consent is not True:
        raise ValueError('Explicit consent required')
    key = secrets.token_hex(8)
    with db() as c:
        c.execute('INSERT INTO speaker VALUES(?,?)',(key,int(time.time())))
    return {'speaker':key}


def stats(speaker=''):
    with db() as c:
        row = c.execute('SELECT count(*)/2 AS pairs, count(DISTINCT speaker) AS speakers, coalesce(sum(duration),0) AS seconds FROM recording').fetchone()
        done = [r[0] for r in c.execute('SELECT sentence FROM pair WHERE speaker=?',(speaker,))]
        return dict(**row, done=done, total=len(PROMPTS))


def save_pair(key, sid, condition, clips):
    if sid not in PROMPTS or condition not in ('quiet','outdoor','indoor','other'):
        raise ValueError('Unknown sentence or condition')
    audio = {k:decode(clips[k]) for k in ('normal','whisper')}
    if any(np.mean(abs(x)>.995)>.002 for x in audio.values()):
        raise ValueError('Clipping detected. Move back and retake.')
    ratio = len(audio['normal'])/len(audio['whisper'])
    if not .4 <= ratio <= 2.5:
        raise ValueError('Very different durations. Check the sentence and retake.')
    files = []
    with LOCK:
        try:
            with db() as c:
                if not c.execute('SELECT 1 FROM speaker WHERE id=?',(key,)).fetchone():
                    raise ValueError('Register a consenting speaker first')
                c.execute('INSERT INTO pair VALUES(?,?,?,?)',(key,sid,condition,int(time.time())))
                for kind,x in audio.items():
                    rel = f'raw/{key}/{kind}/{sid}.wav'
                    digest = hashlib.sha256(x.tobytes()).hexdigest()
                    c.execute('INSERT INTO recording VALUES(?,?,?,?,?,?)',
                              (key,sid,kind,rel,len(x)/SR,digest))
                    path = HOME/rel
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open('xb') as f:
                        files.append(path)
                        f.write(wav(x))
        except Exception as exc:
            for path in files:
                path.unlink(missing_ok=True)
            if isinstance(exc,sqlite3.IntegrityError):
                raise ValueError('Duplicate audio or existing pair') from exc
            raise
    return stats(key)


def splits(keys):
    # Shuffle by stable random IDs, then freeze these assignments within each export.
    ids = sorted(set(keys))
    n = len(ids)
    k = max(1,round(n*.1)) if n>=3 else 0
    return {s:'train' if i<n-2*k else 'validation' if i<n-k else 'test'
            for i,s in enumerate(ids)}


def export(fmt):
    with db() as c:
        records = c.execute("""SELECT p.*,s.consent_at,n.path normal,w.path whisper,
          n.duration normal_seconds,w.duration whisper_seconds FROM pair p
          JOIN speaker s ON p.speaker=s.id
          JOIN recording n USING(speaker,sentence) JOIN recording w USING(speaker,sentence)
          WHERE n.kind='normal' AND w.kind='whisper' ORDER BY p.speaker,p.sentence""").fetchall()
        mapping = splits(r['speaker'] for r in records)
        rows = [dict(**r,transcript=PROMPTS[r['sentence']]['transcript'],rate=SR,
                     consent=True,split=mapping[r['speaker']]) for r in records]
        if not rows:
            raise ValueError('No pairs to export')
        if fmt=='training-json':
            # Explicit private export only, compatible with the existing intake.
            # Stable pseudonym keeps a local speaker together in future exports.
            pairs=[]
            for row in rows:
                pairs.append(dict(speaker=str(uuid.uuid5(uuid.NAMESPACE_URL,'swarai-local:'+row['speaker'])),
                    sentence_id=row['sentence'],transcript=row['transcript'],condition=row['condition'],consent=True,
                    **{kind:base64.b64encode((HOME/row[kind]).read_bytes()).decode() for kind in ('normal','whisper')}))
            return json.dumps({'format':'swarai-pairs-v1','pairs':pairs},ensure_ascii=False).encode()
        if fmt=='json':
            return json.dumps(rows,ensure_ascii=False).encode()
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        meta = buf.getvalue().encode('utf-8-sig')
        if fmt=='csv':
            return meta
        dest = io.BytesIO()
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('metadata.csv',meta)
            z.write(ROOT/'dataset/sentences.csv','sentences.csv')
            for row in rows:
                for kind in ('normal','whisper'):
                    z.write(HOME/row[kind],row[kind])
        return dest.getvalue()


def remember(key,method,transcript,seconds,before,after):
    with db() as c:
        folder = HOME/'history'
        folder.mkdir(exist_ok=True)
        paths = [f'history/{key}-{kind}.wav' for kind in ('input','output')]
        try:
            for path,data in zip(paths,(before,after)):
                (HOME/path).write_bytes(data)
            c.execute('INSERT INTO history VALUES(?,?,?,?,?,?,?)',
                      (key,int(time.time()),method,transcript,seconds,*paths))
        except Exception:
            for path in paths:
                (HOME/path).unlink(missing_ok=True)
            raise


def remove(key, speaker=False):
    with db() as c:
        if speaker:
            files = [r[0] for r in c.execute('SELECT path FROM recording WHERE speaker=?',(key,))]
            c.execute('DELETE FROM speaker WHERE id=?',(key,))
        else:
            files = [p for r in c.execute('SELECT input,output FROM history WHERE id=?',(key,)) for p in r]
            c.execute('DELETE FROM history WHERE id=?',(key,))
        for path in files:
            (HOME/path).unlink(missing_ok=True)
    return {'deleted':len(files)}
