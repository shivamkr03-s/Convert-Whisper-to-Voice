"""Architecture smoke tests on actual CUDA. No checkpoints or reference metrics are created."""
import json, torch
from pathlib import Path
from ml.models import Mapper,loss
def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    torch.manual_seed(2027)
    c=json.loads((Path(__file__).resolve().parents[1]/'ml/config.json').read_text())
    c.update(width=32,layers=1,batch=1)
    for mode in ('baseline','conformer','proposed'):
        dim=848 if mode=='proposed' else 80
        x=torch.randn(1,32,dim,device='cuda')
        y=torch.randn(1,32,80,device='cuda')-6
        p=torch.full((1,32),140.,device='cuda')
        speaker=torch.randn(1,192,device='cuda')
        lengths=torch.tensor([32],device='cuda')
        model=Mapper(mode,c).cuda()
        v,_=loss(model(x,lengths,speaker),y,p,lengths)
        v.backward()
        assert torch.isfinite(v) and torch.isfinite(model.decoder[-1].weight.grad).all()
        print(f'{mode}: CUDA forward/backward smoke test passed; NOT TRAINED',flush=True)
        del model,x,y,p,speaker,lengths,v
        torch.cuda.empty_cache()
    print('CUDA_ARCHITECTURE_SMOKE_TESTS_PASSED')
if __name__=='__main__':main()
