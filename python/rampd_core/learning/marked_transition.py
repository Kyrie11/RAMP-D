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
    marks=logp[...,1:].reshape(*logp.shape[:-1],H,3)
    possible=torch.isfinite(marks).any(-1)
    safe=torch.where(possible[...,None],marks,torch.zeros_like(marks))
    times=safe.logsumexp(-1).masked_fill(~possible,-torch.inf)
    return torch.cat((logp[...,:1],times),-1)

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


def protocol_marked_log_probs(hazard_logits,mark_logits,allowed_marks):
    """Prefix first-transition hazard with *proved* legal mark masks.
    A time slice with no allowed mark has zero event hazard. Unknown must use
    all possible marks, never a mask guessed from the realized future.
    Index zero is no transition within horizon, NOT permanent absence.
    """
    if hazard_logits.ndim<1 or hazard_logits.shape[-1]<1 or mark_logits.shape!=(*hazard_logits.shape,3) or allowed_marks.shape!=mark_logits.shape or allowed_marks.dtype!=torch.bool:raise ValueError('marked support shape')
    if not torch.isfinite(hazard_logits).all() or not torch.isfinite(mark_logits).all():raise ValueError('finite raw logits required')
    possible=allowed_marks.any(-1);survive=torch.where(possible,nn.functional.logsigmoid(-hazard_logits),torch.zeros_like(hazard_logits));log_event=nn.functional.logsigmoid(hazard_logits).masked_fill(~possible,-torch.inf)
    prior=torch.cat((torch.zeros_like(survive[...,:1]),survive.cumsum(-1)[...,:-1]),-1)
    # Avoid all -inf softmax (and NaN backward) on impossible time slices.
    safe=allowed_marks|~possible[...,None];mark=mark_logits.masked_fill(~safe,-torch.inf).log_softmax(-1)
    joint=(prior+log_event)[...,None]+mark
    return torch.cat((survive.sum(-1,keepdim=True),joint.flatten(-2)),-1)


def marked_prefix(logp,h):
    """Marginalize later marked events into finite-window survival."""
    if logp.ndim<1 or (logp.shape[-1]-1)%3 or type(h) is not int or not 1<=h<=(logp.shape[-1]-1)//3:raise ValueError('marked window')
    if torch.isnan(logp).any() or torch.isposinf(logp).any() or not torch.allclose(logp.logsumexp(-1),torch.zeros_like(logp[...,0]),atol=2e-5):raise ValueError('normalized log probabilities required')
    tail=torch.cat((logp[...,:1],logp[...,1+3*h:]),-1)
    possible=torch.isfinite(tail).any(-1,keepdim=True)
    survival=torch.where(possible,tail,torch.zeros_like(tail)).logsumexp(-1,keepdim=True).masked_fill(~possible,-torch.inf)
    return torch.cat((survival,logp[...,1:1+3*h]),-1)


def marked_support_nll(logp,allowed,known):
    """Finite-horizon event/observation evidence likelihood with structural zeros.
    A known label incompatible with a proved protocol support is a data/model
    conflict, never a finite pseudo-loss or an infinite backward pass.
    Unknown/uninformative rows produce no gradient.
    """
    if logp.ndim<2 or (logp.shape[-1]-1)%3 or allowed.shape!=logp.shape or allowed.dtype!=torch.bool or known.shape!=logp.shape[:-1] or known.dtype!=torch.bool:raise ValueError('marked label shape')
    if (known&~allowed.any(-1)).any():raise ValueError('empty evidence support')
    active=known&~allowed.all(-1)
    if not active.any():return None
    p=logp[active];a=allowed[active]
    if torch.isnan(p).any() or torch.isposinf(p).any() or not torch.allclose(p.logsumexp(-1),torch.zeros_like(p[...,0]),atol=2e-5):raise ValueError('normalized marked probability')
    q=p.masked_fill(~a,-torch.inf)
    if not torch.isfinite(q).any(-1).all():raise ValueError('evidence conflicts with declared protocol support')
    return -q.logsumexp(-1).mean()
