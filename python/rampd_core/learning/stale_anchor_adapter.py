"""Statistical age-conditioned anchor correction, separate from safety support.
Normal observations and base parameters are unchanged. No density or physical
bound is inferred from this deterministic correction.
"""
import torch
from torch import nn
from .rea_encoder import current_anchor

class StaleAnchorAdapter(nn.Module):
    def __init__(self,width=16):
        super().__init__();self.net=nn.Sequential(nn.Linear(9,width),nn.SiLU(),nn.Linear(width,4));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        a=current_anchor(x);m=x.get('anchor_is_estimate')
        if m is None or not m.any():return x
        age=x['anchor_age_s'];h=x['history'];valid=h[...,9]>0.5;dt=h[:,:,1:,8]-h[:,:,:-1,8];ok=valid[:,:,1:]&valid[:,:,:-1]&(dt>1e-4);acc=(h[:,:,1:,4:6]-h[:,:,:-1,4:6])/dt.clamp_min(1e-4)[...,None];acc=torch.where(ok[...,None],acc,0.).sum(-2)/ok.sum(-1,keepdim=True).clamp_min(1)
        f=torch.cat((age[...,None],a[...,4:6]/15,a[...,2:4],acc.clamp(-8,8)/4,valid.float().mean(-1,keepdim=True),ok.any(-1,keepdim=True).float()),-1)
        d=2*torch.tanh(self.net(f));new=a.clone();new[...,:2]=a[...,:2]+d[...,:2]*age[...,None].square();new[...,4:6]=a[...,4:6]+d[...,2:]*age[...,None];return {**x,'anchor_state':torch.where(m[...,None],new,a)}

def mask_cached_history(x,age_steps):
    """Controlled dropout at fixed cached cutoff, never hides ego. Does not
    simulate actors never previously observed or true sensor missingness.
    Target identities are the existing factual cohort (offline scope).
    """
    h=x['history'];T=h.shape[2]
    if type(age_steps)!=int or not 1<=age_steps<T:raise ValueError('age beyond available observed history')
    cut=T-1-age_steps;valid=h[...,9]>0.5;eligible=x['actor_mask']&valid[...,:cut+1].any(-1);eligible=eligible.clone();eligible[:,0]=False
    ids=torch.arange(T,device=h.device)[None,None,:];j=torch.where(valid&(ids<=cut),ids,-1).amax(-1);last=h.gather(2,j.clamp_min(0)[...,None,None].expand(-1,-1,1,h.shape[-1])).squeeze(2);age=torch.where(eligible,-last[...,8],0.);new=h.clone();new[:,:,cut+1:]=torch.where(eligible[...,None,None],0.,new[:,:,cut+1:]);a=h[:,:,-1].clone();q=last.clone();q[...,:2]+=q[...,4:6]*age[...,None];q[...,8:]=0.;a=torch.where(eligible[...,None],q,a);return {**x,'history':new,'anchor_state':a,'anchor_is_estimate':eligible,'anchor_age_s':age}
