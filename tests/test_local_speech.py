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
    monkeypatch.setattr(predict,'recognize',lambda x:'परीक्षण')
    x=np.sin(np.arange(2*SR)*.12).astype(np.float32)*.03
    y,rate,text,warning=predict.regenerate_local(x,review_only=True)
    assert y is None and text=='परीक्षण'
    text='नमस्ते '+('शब्द '*900)
    y,rate,returned,warning=predict.regenerate_local(None,corrected=text)
    assert y is None and returned==text.strip() and 'preserved' in warning
