"""Finite-window marked transition and geometry-conditioned motion pilot.
All outputs statistical, never hard permissions or full support.
"""
import torch
from torch import nn
from .relation_context import RelationPilot

class MarkedTransition(nn.Module):
    def __init__(self,H,variant='gated',factor=True,hidden=32):
        super().__init__();self.H=H;self.factor=factor
        self.encoder=RelationPilot(H,'event',variant,hidden);del self.encoder.readout
        self.head=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,1+H*3+(H if factor else 0)))
    def forward(self,x,m):
        z,_=self.encoder.encode(x,m);l=self.head(torch.cat((z[:,0],z.mean(1)),-1))
        if not self.factor:return l.log_softmax(-1)
        time=l[:,:self.H+1].log_softmax(-1);mark=l[:,self.H+1:].reshape(-1,self.H,3).log_softmax(-1)
        return torch.cat((time[:,:1],(time[:,1:,None]+mark).flatten(1)),1)

def marked_target(time,mark,H):
    if time.dtype!=torch.long or mark.dtype!=torch.long or time.shape!=mark.shape or ((time<0)|(time>H)).any() or ((time>0)&((mark<0)|(mark>2))).any() or ((time==0)&(mark!=-1)).any():raise ValueError('marked label')
    return torch.where(time==0,0,1+3*(time-1)+mark).long()

def marginal_time(logp,H):
    if logp.shape[-1]!=1+3*H:raise ValueError('marked shape')
    return torch.cat((logp[:,:1],logp[:,1:].reshape(-1,H,3).logsumexp(-1)),1)

class ProgressOccupancy(nn.Module):
    """Declared corridor only: bounded nonnegative progress and known geometry.
    No extension to general curved roads or real vehicle dynamics implied.
    """
    def __init__(self,H,variant='gated',hidden=32):
        super().__init__();self.encoder=RelationPilot(H,'occupancy',variant,hidden);del self.encoder.readout
        self.head=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,H))
    def forward(self,x,m):
        z,_=self.encoder.encode(x,m);p=x[:,:,0,0]*45
        step=self.head(torch.cat((z,z.mean(1)[:,None].expand_as(z)),-1)).sigmoid()
        path=(p[...,None]+step.cumsum(-1)).clamp(max=45).transpose(1,2)
        # Both declared directions intersect precisely for -8 <= s <= 20.
        margin=torch.minimum(path+8,20-path);return path,margin*4

class AwarenessProxyHead(nn.Module):
    """Estimate per-actor currently observed own-direction release in a declared model.
    This is not a human awareness label or an actual private message supplied as input.
    """
    def __init__(self,H,variant='gated',hidden=32):
        super().__init__();self.encoder=RelationPilot(H,'start',variant,hidden);del self.encoder.readout
        self.head=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,1))
    def forward(self,x,m):
        z,_=self.encoder.encode(x,m);return self.head(torch.cat((z,z.mean(1)[:,None].expand_as(z)),-1)).squeeze(-1)

class ProgressIntervalOccupancy(nn.Module):
    """Marginal logistic progress uncertainty around monotone mean path.
    Contact probability is the mass of the known closed resource interval, not
    a sigmoid of deterministic distance. Marginals are not joint support.
    """
    def __init__(self,H,hidden=32):
        super().__init__();self.path=ProgressOccupancy(H,hidden=hidden);self.scale=nn.Parameter(torch.zeros(H))
    def forward(self,x,m):
        loc,_=self.path(x,m);scale=.03+nn.functional.softplus(self.scale)[None,:,None];a=(-8-loc)/scale;b=(20-loc)/scale
        logp=nn.functional.logsigmoid(b)+nn.functional.logsigmoid(-a)+torch.log(-torch.expm1(a-b));logq=torch.logaddexp(nn.functional.logsigmoid(a),nn.functional.logsigmoid(-b))
        return loc,scale,logp-logq
