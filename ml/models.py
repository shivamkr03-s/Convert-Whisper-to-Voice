import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Mapper(nn.Module):
    """One input row per vocoder frame. Heads predict log(F0/150) and voicing."""
    def __init__(self, mode, config):
        super().__init__()
        w=config['width']
        p=config['dropout']
        self.mode=mode
        self.use_pitch=config['pitch']
        self.ssl=mode=='proposed' and config['ssl']
        self.speaker=mode=='proposed' and config['speaker']
        dim=config['mels']+768*self.ssl
        self.stem=nn.Sequential(nn.Conv1d(dim,w,5,padding=2),nn.BatchNorm1d(w),nn.ReLU(),
                                nn.Dropout(p),nn.Conv1d(w,w,3,padding=1),nn.ReLU())
        if mode=='baseline':
            self.encoder=nn.LSTM(w,w//2,2,batch_first=True,bidirectional=True,dropout=p)
        else:
            from torchaudio.models import Conformer
            self.encoder=Conformer(w,4,4*w,config['layers'],15,dropout=p,use_group_norm=True)
        if self.speaker:
            self.film=nn.Linear(192,2*w)
        self.pitch=nn.Sequential(nn.Linear(w,w//2),nn.ReLU(),nn.Linear(w//2,2))
        self.decoder=nn.Sequential(nn.Linear(w+2,w),nn.ReLU(),nn.Dropout(p),nn.Linear(w,80))

    def forward(self,x,lengths,spk):
        h=self.stem(x.transpose(1,2)).transpose(1,2)
        if self.mode=='baseline':
            packed=pack_padded_sequence(h,lengths.cpu(),batch_first=True,enforce_sorted=False)
            h=pad_packed_sequence(self.encoder(packed)[0],batch_first=True,total_length=x.size(1))[0]
        else:
            pos=torch.arange(x.size(1),device=x.device).float()[:,None]
            freq=torch.arange(0,h.size(2),2,device=x.device).float()
            angles=pos*torch.exp(-math.log(10000)*freq/h.size(2))
            h=h+torch.cat([angles.sin(),angles.cos()],-1).to(h.dtype)
            h,_=self.encoder(h,lengths)
        if self.speaker:
            gain,bias=self.film(F.normalize(spk,dim=-1)).unsqueeze(1).chunk(2,-1)
            h=h*(1+gain)+bias
        pred=self.pitch(h) if self.use_pitch else h.new_zeros(*h.shape[:2],2)
        f0,logit=pred.unbind(-1)
        v=logit.sigmoid()
        mel=self.decoder(torch.cat((h,(f0*v).unsqueeze(-1),v.unsqueeze(-1)),dim=-1))
        return mel-6,f0,logit


def loss(outputs,y,f0,lengths,pitch=True):
    mel,logf,logits=[x.float() for x in outputs]
    mask=torch.arange(y.shape[1],device=y.device)[None,:]<lengths[:,None]
    voiced=(f0>0)&mask
    l1=(mel-y).abs()[mask].mean()
    delta=(mel.diff(dim=1)-y.diff(dim=1)).abs()[mask[:,1:]].mean()
    lp=((logf-torch.log(f0.clamp_min(1)/150)).abs()*voiced).sum()/voiced.sum().clamp_min(1)
    lv=F.binary_cross_entropy_with_logits(logits[mask],voiced[mask].float())
    total=l1+.25*delta+(.5*lp+.2*lv if pitch else 0)
    return total,{'mel':l1.item(),'pitch':lp.item() if pitch else 0.,'voicing':lv.item() if pitch else 0.}
