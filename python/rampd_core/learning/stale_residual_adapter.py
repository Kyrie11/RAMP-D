"""Controlled missingness diagnostic, not a perception or support estimator.
Measured history is never filled with an estimate. The frozen model receives its
original 11-knot history, and a separate statistical anchor when needed.
"""
import torch
from torch import nn
from .rea_encoder import current_anchor


def common_stale_cohort(inputs, delays=(2,5,10,15)):
    """Offline common mask, not an online detection roster."""
    h=inputs["history"];T=h.shape[2];m=inputs["actor_mask"].clone() & (h[:,:,-1,9]==1)
    for d in delays:
        if type(d) is not int or not 0<d<T:raise ValueError("common stale delay")
        m &= h[:,:,T-1-d,9]==1
    m[:,0]=False
    return m


def controlled_stale(inputs, delay, *, history_steps=11, actor_selection=None):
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
        if actor_selection is not None:
            if actor_selection.shape!=m.shape or actor_selection.dtype!=torch.bool or (actor_selection&~m).any():raise ValueError("invalid offline common actor selection")
            m &= actor_selection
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
    def train(self,mode=True):
        super().train(mode);self.base.eval();return self
    def forward(self,x,c,extra):
        with torch.no_grad():p=self.base(x,c)
        return self.correct(x,extra,p)
    def correct(self,x,extra,p):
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


@torch.no_grad()
def physical_missingness_diagnostics(original,x,extra,target,valid,base_prediction,adapted_prediction):
    """Offline additive sufficient statistics. True cutoff state is used ONLY
    for retrospective stratification/oracle diagnostic, not for any model input.
    CA is an unvalidated constant-acceleration point forecast, not hard support.
    """
    m=x['anchor_is_estimate'];cur=original['history'][:,:,-1];a=current_anchor(x)
    age=x['anchor_age_s'];t=x['dt'][:,None,:,None];T=age[...,None,None]+t
    cv=a[:,:,None,:2]+a[:,:,None,4:6]*t
    ca=cv+.5*extra[:,:,None,:]*T.square()
    truth_cv=cur[:,:,None,:2]+cur[:,:,None,4:6]*t
    active=m & (cur[...,9]==1) & valid.any(-1)
    delta_speed=(cur[...,4:6].norm(dim=-1)-a[...,4:6].norm(dim=-1)).abs()
    # sin, cos heading encoding; angle between headings in [0, pi].
    dh=torch.atan2((cur[...,2]*a[...,3]-cur[...,3]*a[...,2]).abs(),cur[...,2]*a[...,2]+cur[...,3]*a[...,3])
    masks={'all':active,'speed_change_ge_1mps':active&(delta_speed>=1.),'heading_change_ge_15deg':active&(dh>=torch.pi/12),'low_change':active&(delta_speed<1.)&(dh<torch.pi/12)}
    def expected(p):
        y=torch.where(valid[...,None],target,0.);xy=torch.where(valid[:,None,:,:,None],p['xy'],0.)
        return ((xy-y[:,None]).norm(dim=-1)*p['logits'].softmax(-1)[:,:,None,None]).sum(1)
    y=torch.where(valid[...,None],target,0.)
    errors={name:(torch.where(valid[...,None],q,0.)-y).norm(dim=-1) for name,q in [('cv',cv),('ca',ca),('oracle_current_cv',truth_cv)]};errors.update(base=expected(base_prediction),adapter=expected(adapted_prediction))
    out={}
    for name,g in masks.items():
        v=valid&g[...,None];out[name]=dict(actors=int(g.sum()),knots=int(v.sum()),anchor_error_sum=float((a[...,:2]-cur[...,:2]).norm(dim=-1)[g].sum()),speed_delta_sum=float(delta_speed[g].sum()),heading_delta_rad_sum=float(dh[g].sum()),**{k+'_error_sum':float(z[v].sum()) for k,z in errors.items()})
    return out
