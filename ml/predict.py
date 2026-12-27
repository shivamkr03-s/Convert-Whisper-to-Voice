from functools import lru_cache
from pathlib import Path
import argparse
import os
import numpy as np
import torch
from ml.audio import decode,clean,wav
from ml.features import inputs,DEVICE,WEIGHTS,RATE,speechbrain,ROOT
from ml.models import Mapper
from ml.private_paths import real_weights_path


@lru_cache(maxsize=1)
def asr():
    from faster_whisper import WhisperModel
    return WhisperModel(str(WEIGHTS/'asr'),device='cpu',compute_type='int8',local_files_only=True)


def recognize(x):
    segments,_=asr().transcribe(x,language='hi',beam_size=4,task='transcribe',vad_filter=False,
                                condition_on_previous_text=False)
    text=' '.join(s.text.strip() for s in segments).strip()
    if not text:
        raise ValueError('No Hindi transcript detected. Try a clearer recording.')
    return text


_asr_dll_handle=None
_gpu_asr_failed=False

@lru_cache(maxsize=1)
def interactive_gpu_asr():
    """Use the existing locally installed Hindi ASR model on CUDA."""
    global _asr_dll_handle
    import ctranslate2
    from faster_whisper import WhisperModel
    if DEVICE!='cuda' or not ctranslate2.get_cuda_device_count():
        raise RuntimeError("CUDA recognizer unavailable")
    if 'float16' not in ctranslate2.get_supported_compute_types('cuda'):
        raise RuntimeError("CUDA float16 unavailable")
    # Windows PyTorch supplies the CUDA DLLs used by CTranslate2.
    if os.name=='nt':
        dll_dir=Path(torch.__file__).parent/'lib'
        if _asr_dll_handle is None:
            _asr_dll_handle=os.add_dll_directory(str(dll_dir))
            os.environ['PATH']=str(dll_dir)+os.pathsep+os.environ.get('PATH','')
    return WhisperModel(str(WEIGHTS/'asr'),device='cuda',compute_type='float16',local_files_only=True)


def recognize_interactive(x,careful=True):
    """Validation-selected whole-clip decoder; preserve the original benchmark."""
    from ml.speech_quality import speech_spans,normalize_chunk,condition_hindi_whisper
    global _gpu_asr_failed
    if DEVICE=='cuda' and not _gpu_asr_failed:
        try:
            model=interactive_gpu_asr()
            segments,_=model.transcribe(condition_hindi_whisper(x,cuda=True) if careful else normalize_chunk(x),language='hi',
                beam_size=5,without_timestamps=careful,task='transcribe',vad_filter=False,
                condition_on_previous_text=False)
            segments=list(segments)
            text=' '.join(seg.text.strip() for seg in segments).strip()
            if not text:
                raise ValueError('No speech recognized. Try a clearer recording.')
            uncertain=any(seg.avg_logprob < -1.6 or
                (seg.no_speech_prob>.6 and seg.avg_logprob < -1) for seg in segments)
            return text,('Recognition confidence is low. Review uncertain words before generating.' if uncertain else '')
        except (ImportError,OSError,RuntimeError):
            _gpu_asr_failed=True
            interactive_gpu_asr.cache_clear()
    # Keep context for CPU users too. Only split when the first decode fails
    # or contains a repeated decoder loop.
    from ml.speech_quality import suspicious_transcript
    try:
        full=recognize(condition_hindi_whisper(x) if careful else normalize_chunk(x))
    except ValueError:
        full=''
    if full and (not careful or not suspicious_transcript(full)):
        return full,''
    if not careful:
        raise ValueError('No Hindi transcript detected. Try a clearer recording.')
    spans=speech_spans(x,careful)
    parts=[];missing=[]
    for i,(start,end) in enumerate(spans):
        try:parts.append(recognize(normalize_chunk(x[start:end])))
        except ValueError:missing.append(i+1)
    text=' '.join(parts).strip()
    if not text and full:return full,suspicious_transcript(full)
    if not text:raise ValueError('No speech recognized. Try a clearer recording.')
    warning=('No words recognized in part(s): '+', '.join(map(str,missing))+'. Review the transcript before generating voice.') if missing else 'Recognition needed a second pass. Check the recovered words before generating.'
    return text,warning


@lru_cache(maxsize=2)
def tts(language="hi"):
    from transformers import VitsModel,AutoTokenizer
    path=WEIGHTS/('tts_en' if language=='en' else 'tts')
    return AutoTokenizer.from_pretrained(path,local_files_only=True),VitsModel.from_pretrained(
        path,local_files_only=True).to(DEVICE).eval()


@lru_cache(maxsize=1)
def load(mode,mtime):
    checkpoint=torch.load(real_weights_path()/(mode+'.pt'),map_location='cpu',weights_only=True)
    if checkpoint['mode']!=mode or checkpoint.get('pilot',True) or checkpoint.get('synthetic',False) or checkpoint['epoch']<1:
        raise ValueError('Install a trained, validation-selected checkpoint')
    c=checkpoint['config']
    model=Mapper(mode,c)
    model.load_state_dict(checkpoint['model'])
    return model.to(DEVICE).eval(),c


@lru_cache(maxsize=1)
def load_experimental(mode,mtime):
    checkpoint=torch.load(ROOT/'results'/(mode+'-synthetic')/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint.get('mode')!=mode or not checkpoint.get('synthetic') or checkpoint.get('pilot',True) or checkpoint.get('epoch',0)<1:
        raise ValueError('Expected trained, labeled synthetic research checkpoint')
    c=checkpoint['config'];model=Mapper(mode,c)
    model.load_state_dict(checkpoint['model'])
    return model.to(DEVICE).eval(),c


@lru_cache(maxsize=1)
def load_residual_experimental(mode,mtime):
    from ml.residual import ResidualMapper
    checkpoint=torch.load(ROOT/'results'/(mode+'-residual-synthetic')/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint.get('mode')!=mode or not checkpoint.get('synthetic') or not checkpoint.get('residual') or checkpoint.get('epoch',0)<1:
        raise ValueError('Expected trained, labeled synthetic residual checkpoint')
    c=checkpoint['config']
    model=ResidualMapper(mode,c)
    model.load_state_dict(checkpoint['model'])
    return model.to(DEVICE).eval(),c


@torch.no_grad()
def regenerate_local(x,corrected=None,careful=True,review_only=False,keep_duration=True,original_seconds=0):
    """Interactive path: preserve words and require review for incomplete output."""
    from ml.speech_quality import text_runs,for_voice,text_chunks,validate_text,suspicious_transcript,join_speech_parts
    transcript=(corrected or '').strip()
    warning=''
    if not transcript:
        if x is None:raise ValueError('Record or upload a whisper first.')
        transcript,warning=recognize_interactive(x,careful)
    if not corrected and not warning:warning=suspicious_transcript(transcript)
    if not review_only and len(transcript)>4000:
        warning='Transcript preserved in full. Split it into shorter passages for synthesis (4,000 characters per generation).'
    if review_only or warning:return None,16000,transcript,warning
    validate_text(transcript)
    runs=[(lang,for_voice(part,lang)) for lang,part in text_runs(transcript)]
    if len(runs)>100 or sum(len(s) for _,s in runs)>4000:
        raise ValueError('Expanded speech exceeds the interactive limit. Split the text into shorter sections.')
    if any(lang=='en' for lang,_ in runs) and not (WEIGHTS/'tts_en'/'.ready').is_file():
        return None,16000,transcript,'English words detected. Install the English TTS component with Setup-Research-Pilot.bat, or use the hosted bilingual mode; no words were silently dropped.'
    audio=[];rate=0
    for lang,part in runs:
        tokenizer,model=tts(lang)
        for chunk in text_chunks(part):
            tokens=tokenizer(chunk,return_tensors='pt').to(DEVICE)
            if tokens.input_ids.shape[-1]<3:raise ValueError('A transcript segment cannot be synthesized; edit it instead of dropping words.')
            sample=model(**tokens).waveform[0].cpu().numpy()
            if not np.isfinite(sample).all() or len(sample)==0 or float(np.std(sample))<1e-7:raise ValueError('Invalid neural synthesis output.')
            sample_rate=model.config.sampling_rate
            if rate and sample_rate!=rate:raise ValueError('The language models have different output rates.')
            rate=sample_rate;audio.append(sample.astype(np.float32))
    if not audio:raise ValueError('No supported text to synthesize.')
    y=join_speech_parts(audio,rate)
    duration=len(y)/rate
    shorter=original_seconds>=3 and duration<original_seconds*.67
    longer=original_seconds>=3 and duration>original_seconds*1.5
    if longer and not corrected:
        return None,rate,transcript,'Generated speech is substantially longer. Check repeated or extra words, then Generate from transcript.'
    if shorter and not corrected:
        return None,rate,transcript,'Generated speech is substantially shorter. Review every word, then Generate from transcript; no shortened audio was returned.'
    if len({lang for lang,_ in runs})>1:warning='Mixed Hindi-English text uses separate neural voices; use Devanagari spellings for a consistent Hindi synthesis voice. Original speaker identity is not preserved.'
    if shorter:warning=(warning+' ' if warning else '')+'Verify the transcript; speaking pace can differ.'
    return y,rate,transcript,warning

@torch.no_grad()
def predict(x,mode):
    if mode=='regen':
        text=recognize(x)
        tokenizer,model=tts()
        tokens=tokenizer(text,return_tensors='pt').to(DEVICE)
        if tokens.input_ids.shape[-1]<3:
            raise ValueError('No supported Hindi text to synthesize')
        y=model(**tokens).waveform[0].cpu().numpy()
        return y,model.config.sampling_rate,text
    if mode in ('baseline_residual_exp','conformer_residual_exp','proposed_residual_exp'):
        from ml.residual import residual_inputs
        mode=mode.removesuffix('_residual_exp')
        path=ROOT/'results'/(mode+'-residual-synthetic')/'best.pt'
        model,c=load_residual_experimental(mode,path.stat().st_mtime_ns)
        h,s=residual_inputs(x,mode,c)
        mel,_,_=model(h[None].to(DEVICE),torch.tensor([len(h)],device=DEVICE),s[None].to(DEVICE))
        y=speechbrain('hifigan').decode_batch(mel.transpose(1,2)).reshape(-1).cpu().numpy()
        if not np.isfinite(y).all() or y.std()<1e-6:raise ValueError('Invalid residual vocoder output')
        return y/max(1.,np.max(np.abs(y))),RATE,''
    if mode in ('baseline_exp','conformer_exp','proposed_exp'):
        mode=mode.removesuffix('_exp')
        path=ROOT/'results'/(mode+'-synthetic')/'best.pt'
        model,c=load_experimental(mode,path.stat().st_mtime_ns)
        return synthesize_direct(x,mode,model,c)
    if mode not in ('baseline','conformer','proposed'):
        raise ValueError('Unknown model')
    model,c=load(mode,(real_weights_path()/(mode+'.pt')).stat().st_mtime_ns)
    return synthesize_direct(x,mode,model,c)

@torch.no_grad()
def synthesize_direct(x,mode,model,c):
    h,s=inputs(x,mode,c)
    mel,_,_=model(h[None].to(DEVICE),torch.tensor([len(h)],device=DEVICE),s[None].to(DEVICE))
    y=speechbrain('hifigan').decode_batch(mel.transpose(1,2)).reshape(-1).cpu().numpy()
    if not np.isfinite(y).all() or y.std()<1e-6:
        raise ValueError('Invalid vocoder output')
    return y/max(1.,np.max(np.abs(y))),RATE,''


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=['baseline','conformer','proposed','regen'],default='baseline')
    a=p.parse_args()
    y,rate,transcript=predict(clean(decode(a.source.read_bytes())),a.mode)
    if transcript:
        print(transcript)
    with a.output.open('xb') as file:
        file.write(wav(y,rate))
