"""Controlled missingness diagnostic, not a perception or support estimator.
Measured history is never filled with an estimate. The frozen model receives its
original 11-knot history, and a separate statistical anchor when needed.
"""
import torch
from torch import nn
from .rea_encoder import current_anchor


def controlled_stale(inputs, delay, *, history_steps=11):
    """Withhold a suffix of known tracks. Selection is conditional on the
    factual roster (offline experiment), not a deployable detection policy.
    Earlier history only is used for the estimate; actors lacking an earlier
    valid anchor are not corrupted. The logged ego query is never altered.
    """
    h=inputs['history'];T=h.shape[2]
    if type(delay) is not int or not 0<=delay<T or not 1<=history_steps<=T:raise ValueError('controlled missingness history')
    x={**inputs,'history':h[:,:,-history_steps:].clone()}
    cur=x['history'][:,:,-1];anchor=cur.clone();m=torch.zeros_like(inputs['actor_mask']);age=torch.zeros_like(cur[...,0]);extra=torch.zeros_like(cur[...,:2])
    if delay:
        j=T-1-delay;v=h[:,:,j];m=inputs['actor_mask'] & (v[...,9]==1) & (cur[...,9]==1);m[:,0]=False
        age=torch.where(m,-v[...,8],age)
        if (age[m]<=0).any():raise ValueError('nonpositive stale age')
        a=v.clone();a[...,:2]+=a[...,4:6]*age[...,None];a[...,8:]=0.
        anchor=torch.where(m[...,None],a,cur)
        # Every retained slot after the artificial last observation is masked.
        start=max(0,history_steps-delay)
        x['history'][:,:,start:]=torch.where(m[...,None,None],0.,x['history'][:,:,start:])
        if j>0:
            prev=h[:,:,j-1];dt=v[...,8]-prev[...,8];ok=m&(prev[...,9]==1)&(dt>1e-4)
            extra=torch.where(ok[...,None],(v[...,4:6]-prev[...,4:6])/dt.clamp_min(1e-4)[...,None],0.).clamp(-8.,8.)
    x.update(anchor_state=anchor,anchor_is_estimate=m,anchor_age_s=age)
    current_anchor(x)
    return x,extra


class StaleResidualAdapter(nn.Module):
    """Small trajectory correction only on deliberately stale actors. No change
    to shared prior, base weights, normal actors' decoded trajectories or support.
    """
    def __init__(self,base,hidden=32):
        super().__init__();self.base=base.eval()
        for p in base.parameters():p.requires_grad_(False)
        self.correction=nn.Sequential(nn.Linear(10,hidden),nn.SiLU(),nn.Linear(hidden,2))
        nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)
    def forward(self,x,c,extra):
        with torch.no_grad():p=self.base(x,c)
        m=x['anchor_is_estimate'];a=current_anchor(x)
        if not m.any():return p
        B,K,A,H,_=p['xy'].shape
        # Use local residual motion, not absolute global position.
        age=x['anchor_age_s'];dt=x['dt'][:,None,None,:,None].expand(B,K,A,H,1)
        cv=a[:,None,:,None,:2]+a[:,None,:,None,4:6]*dt
        expand=lambda z:z[:,None,:,None,:].expand(B,K,A,H,z.shape[-1])
        features=torch.cat((expand(a[...,2:6]),expand(extra),expand(age[...,None]),dt,p['xy']-cv),-1)
        delta=self.correction(features)*dt
        return dict(logits=p['logits'],xy=torch.where(m[:,None,:,None,None],p['xy']+delta,p['xy']))
