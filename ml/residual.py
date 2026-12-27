"""Experimental content-preserving residual log-mel mapping.

Does not replace deployed checkpoints. Starts at source-mel reconstruction,
then learns a bounded residual, using the existing Mapper encoder family.
"""
import torch
from torch import nn
from ml.models import Mapper
from ml.features import target, resize, inputs, Pairs
from ml.audio import clean, decode
from pathlib import Path

class ResidualMapper(Mapper):
    def __init__(self, mode, config):
        super().__init__(mode, config)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
    def forward(self,x,lengths,spk):
        features,source=x[...,:-80],x[...,-80:]
        delta,f0,voicing=super().forward(features,lengths,spk)
        # Starting at zero change keeps the source spectral content. Bounded
        # residual avoids extreme spectral distortion on limited data.
        return source+4*torch.tanh((delta+6)/4),f0,voicing

def residual_inputs(x,mode,c):
    features,speaker=inputs(x,mode,c)
    source,_=target(x)
    return torch.cat([features,resize(source,len(features))],dim=-1),speaker

class ResidualPairs(Pairs):
    def __getitem__(self,i):
        features,mel,pitch,speaker=super().__getitem__(i)
        row=self.rows[i]
        x=clean(decode(Path(row['whisper']).read_bytes()),self.c['denoise'])
        source,_=target(x)
        return torch.cat([features,resize(source,len(features))],dim=-1),mel,pitch,speaker
