"""Public-history-only temporal pilot. No private receipt, future ego action or safety labels.
The observation label is a declared own-direction release proxy, not human intent.
"""
import torch
from torch import nn
from .relation_context import RelationPilot

class PublicTemporal(nn.Module):
    def __init__(self, variant='gru', hidden=32, history=8):
        super().__init__()
        if variant not in ('instant','gru','attention'): raise ValueError('variant')
        self.variant=variant; self.history=history
        self.encoder=RelationPilot(8,'start','gated',hidden); del self.encoder.readout
        self.fuse=nn.Linear(2*hidden,hidden)
        if variant=='gru': self.seq=nn.GRU(hidden,hidden,batch_first=True)
        if variant=='attention':
            self.pos=nn.Parameter(torch.zeros(history,hidden)); self.seq=nn.MultiheadAttention(hidden,4,batch_first=True)
        self.readout=nn.Linear(hidden,1)
    def encode(self,x,m,valid):
        # x [B,L,A,S,F]; valid is right-padded prefix mask, at least one true.
        if x.ndim!=5 or m.shape!=x.shape[:-1] or valid.shape!=x.shape[:2] or valid.dtype!=torch.bool or not valid[:,0].all() or (valid[:,1:]&~valid[:,:-1]).any(): raise ValueError('prefix contract')
        B,L,A,S,F=x.shape
        if L!=self.history: raise ValueError('history size')
        # Padding uses a valid copy of the last observed frame upstream; it is
        # excluded from sequence readout. No padding contents may affect valid frames.
        x=torch.where(valid[:,:,None,None,None],x,x[:,:1]); m=torch.where(valid[:,:,None,None],m,m[:,:1])
        z,_=self.encoder.encode(x.reshape(B*L,A,S,F),m.reshape(B*L,A,S)); z=z.reshape(B,L,A,-1)
        z=self.fuse(torch.cat((z,z.mean(2,keepdim=True).expand_as(z)),-1)); D=z.shape[-1]
        z=z.transpose(1,2).reshape(B*A,L,D); keep=valid[:,None].expand(B,A,L).reshape(B*A,L)
        if self.variant=='gru': z,_=self.seq(z)
        elif self.variant=='attention':
            z=z+self.pos[:L]; causal=torch.ones(L,L,dtype=torch.bool,device=z.device).triu(1)
            z,_=self.seq(z,z,z,attn_mask=causal,key_padding_mask=~keep,need_weights=False)
        ix=keep.long().sum(1)-1
        return z[torch.arange(B*A,device=z.device),ix].reshape(B,A,D)
    def forward(self,x,m,valid): return self.readout(self.encode(x,m,valid)).squeeze(-1)


def hazard_log_probs(logits):
    """Discrete first-event distribution: index 0 = survival through horizon.
    Prefix marginals invariant to appended hazard logits; no 'never' assertion.
    """
    if logits.ndim<1 or logits.shape[-1]<1 or not torch.isfinite(logits).all(): raise ValueError('hazard logits')
    survive=nn.functional.logsigmoid(-logits); prior=torch.cat((torch.zeros_like(survive[...,:1]),survive.cumsum(-1)[...,:-1]),-1)
    return torch.cat((survive.sum(-1,keepdim=True),prior+nn.functional.logsigmoid(logits)),-1)


def truncate_time(logp,h):
    """Marginalize later events into no-event-within-h, not permanent absence."""
    if logp.ndim<1 or type(h) is not int or not 1<=h<logp.shape[-1]: raise ValueError('horizon')
    if torch.isnan(logp).any() or torch.isposinf(logp).any() or not torch.allclose(logp.logsumexp(-1),torch.zeros_like(logp[...,0]),atol=2e-5):raise ValueError('normalized log probabilities required')
    tail=torch.cat((logp[...,:1],logp[...,h+1:]),-1);possible=torch.isfinite(tail).any(-1,keepdim=True)
    survival=torch.where(possible,tail,torch.zeros_like(tail)).logsumexp(-1,keepdim=True).masked_fill(~possible,-torch.inf)
    return torch.cat((survival,logp[...,1:h+1]),-1)

class FrozenTimeMark(nn.Module):
    """Separate conditional mark head, time model frozen. No mark gradient into time.
    A separately trained time model may be supplied; logits are log probabilities.
    """
    def __init__(self,time_model,H=8,hidden=32):
        super().__init__();self.time_model=time_model.requires_grad_(False);self.time_model.eval();self.H=H
        self.mark=RelationPilot(H,'event','gated',hidden);del self.mark.readout
        self.readout=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,H*3))
    def train(self,mode=True):
        super().train(mode);self.time_model.eval();return self
    def forward(self,x,m):
        with torch.no_grad(): time,_=self.time_model(x,m)
        z,_=self.mark.encode(x,m);mark=self.readout(torch.cat((z[:,0],z.mean(1)),-1)).reshape(-1,self.H,3).log_softmax(-1)
        return torch.cat((time[:,:1],(time[:,1:,None]+mark).flatten(1)),1)
