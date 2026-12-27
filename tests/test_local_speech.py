import numpy as np
import pytest
from ml.audio import SR
from ml.speech_quality import speech_spans,normalize_chunk,text_runs,spoken_digits,text_chunks,validate_text

def test_local_pause_coverage():
    x=np.zeros(9*SR,dtype=np.float32)
    for start,end,level in [(0.2,2.7,.03),(3.15,5.8,.07),(6.35,8.6,.025)]:
        n=int(end*SR)-int(start*SR)
        x[int(start*SR):int(end*SR)]=level*np.sin(np.arange(n)*.137)
    spans=speech_spans(x)
    assert len(spans)==3 and spans[0][0]==0 and spans[-1][1]==len(x)
    assert all(a[1]==b[0] for a,b in zip(spans,spans[1:]))
    assert speech_spans(x,False)==[(0,len(x))]
    assert np.max(np.abs(normalize_chunk(x)))<=1

def test_local_mixed_and_full_text():
    phrase='नमस्ते engineering college में आपका स्वागत है'
    assert text_runs(phrase)==[('hi','नमस्ते'),('en','engineering college'),('hi','में आपका स्वागत है')]
    assert spoken_digits('year 2027','en')=='year two zero two seven'
    assert spoken_digits('नंबर १२','hi')=='नंबर एक दो'
    full=(phrase+' ')*50+'FINAL_END'
    assert ' '.join(text_chunks(full))==full.strip()
    validate_text(phrase)
    with pytest.raises(ValueError):validate_text('سلام')

def test_review_no_output_without_ready_model(monkeypatch):
    from ml import predict
    monkeypatch.setattr(predict,'recognize_interactive',lambda x,careful:('परीक्षण',''))
    x=np.sin(np.arange(2*SR)*.12).astype(np.float32)*.03
    y,rate,text,warning=predict.regenerate_local(x,review_only=True)
    assert y is None and text=='परीक्षण'
    text='नमस्ते '+('शब्द '*900)
    y,rate,returned,warning=predict.regenerate_local(None,corrected=text)
    assert y is None and returned==text.strip() and 'preserved' in warning

def test_join_speech_parts_and_repeat():
    from ml.speech_quality import join_speech_parts,suspicious_transcript
    a=np.zeros(SR,dtype=np.float32);b=a.copy()
    a[1600:14400]=.03*np.sin(np.arange(12800)*.13)
    b[1600:14400]=.2*np.sin(np.arange(12800)*.17)
    out=join_speech_parts([a,b],SR)
    assert 25600<=len(out)<2*SR+1000
    assert np.isfinite(out).all() and np.max(abs(out))<=1
    assert out[0]==0 and out[-1]==0
    assert suspicious_transcript("hello there hello there hello there")
    assert suspicious_transcript("\u0928\u092e\u0938\u094d\u0924\u0947 "*3)
    assert not suspicious_transcript("I am practicing Hindi today")

def test_local_recognizer_review_and_cuda_fallback(monkeypatch):
    from ml import predict
    from types import SimpleNamespace
    x=np.sin(np.arange(SR)*.12).astype(np.float32)*.03
    monkeypatch.setattr(predict,'DEVICE','cuda')
    monkeypatch.setattr(predict,'_gpu_asr_failed',False)
    class Model:
        def transcribe(self, samples, **kwargs):
            assert kwargs['beam_size']==5 and kwargs['without_timestamps'] is True
            from ml.speech_quality import condition_hindi_whisper
            np.testing.assert_allclose(samples,condition_hindi_whisper(x,cuda=True))
            assert len(samples)==SR and np.isfinite(samples).all()
            return [SimpleNamespace(text="hello world",avg_logprob=-2,no_speech_prob=.1)],None
    monkeypatch.setattr(predict,'interactive_gpu_asr',lambda:Model())
    result,warning=predict.recognize_interactive(x)
    assert result=='hello world' and 'confidence' in warning
    out,rate,transcript,warning=predict.regenerate_local(x)
    assert out is None and transcript=='hello world' and warning
    class Failed:
        def __call__(self):raise RuntimeError("CUDA unavailable")
        def cache_clear(self):pass
    monkeypatch.setattr(predict,'interactive_gpu_asr',Failed())
    monkeypatch.setattr(predict,'recognize',lambda x:'fallback')
    assert predict.recognize_interactive(x)==('fallback','')


def test_validation_selected_hindi_conditioning():
    from ml.speech_quality import condition_hindi_whisper
    time=np.arange(SR,dtype=np.float32)/SR
    x=(.02*np.sin(2*np.pi*400*time)+.02*np.sin(2*np.pi*3500*time)).astype(np.float32)
    y=condition_hindi_whisper(x)
    assert len(x)==len(y)
    assert np.isfinite(y).all() and np.max(abs(y))<=.92
    # Quiet and silence remain finite, rather than introducing fabricated samples.
    z=condition_hindi_whisper(np.zeros(SR,dtype=np.float32))
    assert np.count_nonzero(z)==0
    with pytest.raises(ValueError):condition_hindi_whisper(np.array([np.nan],dtype=np.float32))


def test_cpu_retries_only_if_needed(monkeypatch):
    from ml import predict
    monkeypatch.setattr(predict,'DEVICE','cpu')
    x=np.zeros(6*SR,dtype=np.float32)
    x[100:SR*2]=.03
    x[SR*3:SR*5]=.06
    sizes=[]
    def decode(samples):
        sizes.append(len(samples))
        return 'नमस्ते आप कैसे हैं'
    monkeypatch.setattr(predict,'recognize',decode)
    assert predict.recognize_interactive(x)==('नमस्ते आप कैसे हैं','')
    assert sizes==[len(x)]
    replies=iter(['कल कल कल','कल घर जाना है'])
    monkeypatch.setattr(predict,'recognize',lambda samples:next(replies))
    text,warning=predict.recognize_interactive(x[:SR])
    assert text=='कल घर जाना है' and 'second pass' in warning
    assert text_runs('नमस्ते world।')==[('hi','नमस्ते'),('en','world।')]


def test_reviewed_voice_symbols_and_digits():
    from ml.speech_quality import for_voice
    assert for_voice('AI 57','en') == 'A I five seven'
    assert for_voice('ख़रीदना ५','hi') == 'ख़रीदना पाँच'
    validate_text('567')
    with pytest.raises(ValueError):for_voice('मूल्य ₹','hi')
    with pytest.raises(ValueError):for_voice('a'*141,'en')


def test_asr_copy_preserves_endpoints():
    from ml.speech_quality import condition_hindi_whisper
    source=np.zeros(32000,dtype=np.float32)
    source[-1]=.05
    conditioned=condition_hindi_whisper(source,cuda=True)
    assert len(conditioned)==len(source) and abs(conditioned[-1])>.01
    assert source[-1]==np.float32(.05) and np.count_nonzero(source)==1
