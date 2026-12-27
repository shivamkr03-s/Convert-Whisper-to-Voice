"""Interactive local speech coverage and reviewed bilingual TTS; benchmark recognizer unchanged."""
import re
import unicodedata
import numpy as np
from ml.audio import SR

def speech_spans(x, careful=True):
    if not careful or len(x)<4*SR:return [(0,len(x))]
    hop=320
    rms=np.array([np.sqrt(np.mean(x[i:i+hop]**2)) for i in range(0,len(x),hop)])
    p90,floor=np.percentile(rms,[90,15])
    if p90<.00015:return [(0,len(x))]
    threshold=max(.00006,min(p90*.22,max(p90*.055,floor*2.2)))
    pauses=[];i=0
    while i<len(rms):
        if rms[i]>threshold:i+=1;continue
        start=i
        while i<len(rms) and rms[i]<=threshold:i+=1
        if i-start>=12 and start>0 and i<len(rms):pauses.append((i+start)*hop//2)
    cuts=[0]
    for at in pauses:
        if len(cuts)>=5:break
        if at-cuts[-1]>=2.2*SR and len(x)-at>=1.4*SR:cuts.append(at)
    cuts.append(len(x))
    return list(zip(cuts,cuts[1:]))

def normalize_chunk(x):
    y=x-np.mean(x)
    gain=min(24,.92/max(float(abs(y).max()),1e-9),.09/max(float(np.sqrt(np.mean(y*y))),1e-9))
    return (y*gain).astype(np.float32)

def condition_hindi_whisper(x,*,cuda=False):
    """Validation-selected gentle low-frequency tilt for Hindi ASR (not audio output)."""
    from scipy.signal import butter,sosfilt
    raw=np.asarray(x,dtype=np.float32)
    if raw.ndim!=1 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("Expected finite mono audio")
    # The two decoders have different validation results. Leave the CPU
    # preset alone, and filter only the recognition copy.
    cutoff,gain=(600,2.0) if cuda else (1200,.7)
    low=sosfilt(butter(1,cutoff,fs=SR,output='sos'),raw)
    return normalize_chunk((raw+gain*low).astype(np.float32))


def text_runs(text, preferred='hi'):
    tokens=re.findall(r"[\u0900-\u0963\u0970-\u097f]+|[A-Za-z]+(?:['-][A-Za-z]+)*|[^\u0900-\u0963\u0970-\u097fA-Za-z]+",text.strip())
    runs=[];pending=''
    for token in tokens:
        lang='hi' if re.search(r'[\u0900-\u0963\u0970-\u097f]',token) else 'en' if re.search('[A-Za-z]',token) else None
        if not lang:pending+=token;continue
        if runs and runs[-1][0]==lang:runs[-1]=(lang,runs[-1][1]+pending+token)
        else:
            if runs:runs[-1]=(runs[-1][0],runs[-1][1]+pending)
            runs.append((lang,token if len(runs) else pending+token))
        pending=''
    if runs:runs[-1]=(runs[-1][0],runs[-1][1]+pending)
    return [(lang,s.strip()) for lang,s in (runs or [(preferred,text)]) if s.strip()]

def spoken_digits(text,lang):
    words=['शून्य','एक','दो','तीन','चार','पाँच','छह','सात','आठ','नौ'] if lang=='hi' else ['zero','one','two','three','four','five','six','seven','eight','nine']
    return ' '.join(re.sub(r'[0-9०-९]+',lambda m:' '+' '.join(words[int(c)] for c in m.group())+' ',text).split())

def text_chunks(text, limit=140):
    chunks=[];current=''
    for word in text.split():
        if current and len(current)+1+len(word)>limit:chunks.append(current);current=''
        current+=(' ' if current else '')+word
    if current:chunks.append(current)
    return chunks

def validate_text(text):
    if not text.strip():raise ValueError('Enter or review the transcript first.')
    if any(unicodedata.category(c)[0] in 'LM' and not(c.isascii() or '\u0900'<=c<='\u097f') for c in text):
        raise ValueError('Unsupported script detected. Review in Devanagari Hindi or English before generating.')
    if not re.search(r'[A-Za-z0-9\u0900-\u097f]',text):
        raise ValueError('No supported spoken text. Review the transcript.')


def suspicious_transcript(text):
    # Python \w excludes some combining marks in Hindi; use Unicode categories.
    words="".join(c if c.isspace() or unicodedata.category(c)[0] in 'LMN' else ' ' for c in text.casefold()).split()
    for size in range(1,6):
        for i in range(len(words)-size*3+1):
            a=words[i:i+size]
            if a==words[i+size:i+size*2]==words[i+size*2:i+size*3]:
                return "Repeated words or phrases detected. Review the transcript before generating speech."
    return ""

def join_speech_parts(parts,rate):
    if not parts:raise ValueError("No speech parts")
    processed=[];edge=round(rate*.026);fade=round(rate*.006)
    for part in parts:
        x=np.asarray(part,dtype=np.float32)
        threshold=max(.0005,float(np.max(abs(x)))*.006)
        active=np.flatnonzero(abs(x)>=threshold)
        if not len(active):raise ValueError("Empty generated speech part")
        y=x[max(0,active[0]-edge):min(len(x),active[-1]+edge+1)].copy()
        values=y[abs(y)>threshold]
        rms=float(np.sqrt(np.mean(values**2))) if len(values) else 0
        gain=min(1.65,.92/max(float(abs(y).max()),1e-9),.13/max(rms,1e-9))
        y*=gain
        n=min(fade,len(y)//2)
        if n:
            window=np.linspace(0,1,n,dtype=np.float32)
            y[:n]*=window;y[-n:]*=window[::-1]
        processed.append(y)
    return np.concatenate([a for i,v in enumerate(processed) for a in ((np.zeros(round(rate*.055),np.float32),v) if i else (v,))])


def for_voice(text,lang):
    # Expand the synthesis copy only
    text=unicodedata.normalize('NFC',text).replace('\u200c','').replace('\u200d','')
    text=re.sub(r'\b[A-Z]{2,8}\b',lambda m:' '.join(m[0]),spoken_digits(text,lang),flags=re.ASCII)
    letters=re.sub(r'''[\s.!?,'"“”‘’():;…\u0964\u0965–—-]''','',text)
    unsupported=(r'[^\u0901-\u0903\u0905-\u090a\u090f-\u0911\u0913-\u0918\u091a-\u0928\u092a-\u0930\u0932\u0935-\u0939\u093c\u093e-\u0943\u0945\u0947-\u0949\u094b-\u094d]'
                 if lang=='hi' else r'[^A-Za-z]')
    if not re.search(r'[A-Za-z\u0905-\u0939]',letters) or re.search(unsupported,letters):
        raise ValueError('Some characters have no voice token. Spell out symbols or unsupported letters.')
    if any(len(w)>140 for w in text.split()):
        raise ValueError('Separate words with spaces before generating.')
    return text
