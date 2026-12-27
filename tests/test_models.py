import pytest
import json
from pathlib import Path
torch=pytest.importorskip('torch')
from ml.models import Mapper,loss
from ml.features import align,collate,target
from tests.test_core import fixture,decode


@pytest.mark.parametrize('mode',['baseline','conformer','proposed'])
def test_forward_backward(mode,tmp_path):
    c=json.loads(Path('ml/config.json').read_text())
    c.update(width=32,layers=1)
    dim=848 if mode=='proposed' else 80
    batch=[(torch.randn(n,dim),torch.randn(n,80)-6,torch.ones(n)*140,torch.randn(192)) for n in (17,25)]
    x,y,p,s,l=collate(batch)
    model=Mapper(mode,c)
    out=model(x,l,s)
    assert out[0].shape==y.shape
    val,_=loss(out,y,p,l)
    y[0,17:]=999
    assert torch.allclose(val,loss(out,y,p,l)[0])
    val.backward()
    assert torch.isfinite(model.decoder[-1].weight.grad).all()
    torch.save(model.state_dict(),tmp_path/'test.pt')
    model.load_state_dict(torch.load(tmp_path/'test.pt',weights_only=True))


def test_vocoder_features():
    mel,_=target(decode(fixture()))
    ids=align(mel,mel[::2])
    assert mel.shape[1]==80 and ids.shape==(len(mel),)
    assert torch.isfinite(mel).all() and (ids.diff()>=0).all()


def test_overfit():
    torch.manual_seed(0)
    c=json.loads(Path('ml/config.json').read_text())
    c.update(width=32,dropout=0)
    model=Mapper('baseline',c)
    opt=torch.optim.AdamW(model.parameters(),lr=.005)
    x=torch.randn(1,24,80)
    l=torch.tensor([24])
    s=torch.zeros(1,192)
    values=[]
    for _ in range(30):
        opt.zero_grad()
        v,_=loss(model(x,l,s),torch.full_like(x,-5),torch.full((1,24),145.),l)
        values.append(v.item())
        v.backward()
        opt.step()
    assert values[-1]<values[0]


@pytest.mark.parametrize('mode',['baseline','conformer','proposed'])
def test_residual_identity_and_grad(mode):
    from ml.residual import ResidualMapper
    c=json.loads(Path('ml/config.json').read_text())
    c.update(width=32,layers=1,dropout=0.)
    n=848 if mode=='proposed' else 80
    x=torch.randn(1,24,n+80)
    l=torch.tensor([24]);s=torch.zeros(1,192)
    model=ResidualMapper(mode,c).eval()
    pred,f0,v=model(x,l,s)
    assert torch.allclose(pred,x[:,:,-80:])
    y=x[:,:,-80:]+.5
    val,_=loss((pred,f0,v),y,torch.ones((1,24))*140,l)
    val.backward()
    assert torch.isfinite(model.decoder[-1].weight.grad).all()
    assert model.decoder[-1].weight.grad.abs().sum()>0