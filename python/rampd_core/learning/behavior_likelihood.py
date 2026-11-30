"""Soft public motion evidence for finite protocol hypotheses.
Likelihood weights and hard support are separate. Only exact declared public
signal observations can remove hypotheses here; noisy motion never does.
"""
import torch
from torch import nn

class MotionNoiseLikelihood(nn.Module):
    """Learn conditional observation noise, not the actual latent world identity."""
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(2,16),nn.SiLU(),nn.Linear(16,1))
    def scale(self,expected):
        return .03+torch.nn.functional.softplus(self.net(expected).squeeze(-1))
    def forward(self,expected,observed):
        scale=self.scale(expected);res=observed-expected[...,0]
        return -.5*(res/scale).square()-scale.log()-.5*torch.log(expected.new_tensor(2*3.141592653589793))

class SoftWorldBelief:
    def __init__(self,count,prior=None):
        if type(count) is not int or count<1:raise ValueError('world count')
        p=torch.ones(count,dtype=torch.float64) if prior is None else torch.as_tensor(prior,dtype=torch.float64).clone()
        if p.shape!=(count,) or not torch.isfinite(p).all() or (p<=0).any():raise ValueError('positive finite prior')
        self.logw=p.log()-p.log().logsumexp(0)
        self.support=torch.ones(count,dtype=torch.bool);self.k=-1;self.posterior_unknown=False
    def update(self,k,compatible,log_likelihood):
        c=torch.as_tensor(compatible);l=torch.as_tensor(log_likelihood,dtype=torch.float64).detach()
        if type(k) is not int or k!=self.k+1 or c.dtype!=torch.bool or c.shape!=self.support.shape or l.shape!=self.support.shape or not torch.isfinite(l[self.support&c]).all():raise ValueError('prefix likelihood contract')
        self.k=k;self.support &= c
        self.logw=torch.where(self.support,self.logw+l,torch.full_like(self.logw,-torch.inf))
        if not self.support.any():return None
        # Extreme finite log likelihoods can overflow after addition or when
        # a later exact observation excludes the only representable mass.
        # Preserve the hard support; do not fabricate a uniform posterior.
        if self.posterior_unknown or not torch.isfinite(self.logw[self.support]).all():
            self.posterior_unknown=True
            return None
        self.logw-=self.logw.logsumexp(0)
        if not torch.isfinite(self.logw[self.support]).all():
            self.posterior_unknown=True
            return None
        return self.logw.exp().clone()
