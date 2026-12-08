"""One sampled motion definition, multiple views; no human intent or causal label.
The public vehicle cohort matches raw_queue_context_rows; existing legacy
all-category full-window proxy remains unchanged for historical comparisons.
"""
import torch
import torch.nn.functional as F


def start_support(inputs, target, valid):
    if target.ndim!=4 or target.shape[-1]!=2 or target.shape[:-1]!=valid.shape or valid.dtype!=torch.bool or not target.shape[2]:
        raise ValueError('target/mask shape')
    cur=inputs['history'][:,:,-1];cohort=inputs['actor_mask'] & (cur[...,9]==1) & (inputs['category'][...,0]==1) & (cur[...,4:6].norm(dim=-1)<.3)
    cohort=cohort.clone();cohort[:,0]=False
    if not torch.isfinite(target[valid]).all():raise ValueError('nonfinite observed target')
    safe=torch.where(valid[...,None],target,cur[:,:,None,:2]);hit=valid & ((safe-cur[:,:,None,:2]).norm(dim=-1)>=.5)
    before=(hit.long().cumsum(-1)-hit.long())==0
    # Bin 0 = no sampled hit in window. Unknown earlier bins remain possible.
    allowed=torch.cat((~hit.any(-1,keepdim=True),before & (~valid|hit)),dim=-1)
    return allowed,cohort


def start_mode_mass(pred,inputs,*,soft=False,temperature_m=.15):
    """Shared mode votes for the first sampled >=0.5m displacement.
    Soft version uses monotone running maximum CDF, not independent hazards at
    each knot (which would accumulate spurious hits for stationary paths).
    Neither mode vote nor smoothed vote is a full radial-mixture event density.
    """
    xy=pred['xy'];cur=inputs['history'][:,:,-1,:2];logits=pred['logits']
    if xy.ndim!=5 or xy.shape[:2]!=logits.shape or xy.shape[0]!=cur.shape[0] or xy.shape[2]!=cur.shape[1] or xy.shape[-1]!=2 or xy.shape[3]<1 or not torch.isfinite(xy).all() or not torch.isfinite(logits).all():raise ValueError('prediction shape/value')
    dist=(xy-cur[:,None,:,None]).norm(dim=-1).cummax(-1).values
    if soft:
        if not 0<temperature_m<10:raise ValueError('temperature')
        cdf=torch.sigmoid((dist-.5)/temperature_m)
    else:cdf=(dist>=.5).to(xy.dtype)
    mass=torch.cat((1-cdf[...,-1:],cdf[...,:1],cdf[...,1:]-cdf[...,:-1]),-1)
    return (logits.softmax(-1)[:,:,None,None]*mass).sum(1)


def partial_start_aux(pred,inputs,target,valid,*,temperature_m=.15):
    allowed,cohort=start_support(inputs,target,valid);active=cohort & ~allowed.all(-1)
    if not active.any():return None,0
    p=start_mode_mass(pred,inputs,soft=True,temperature_m=temperature_m)
    q=(p*allowed).sum(-1)
    return -q[active].clamp_min(1e-8).log().mean(),int(active.sum())


def speed_views(inputs,target,valid,actual_dt):
    """Last-window endpoint secant vs polyline mean speed on fully valid knots.
    No inference of instantaneous velocity or braking; actual time is target-only.
    """
    if target.shape[-2]<6 or actual_dt.shape!=(len(target),target.shape[-2]) or not torch.isfinite(actual_dt).all() or not (actual_dt[:,0]>0).all() or not (actual_dt.diff(dim=-1)>0).all():raise ValueError('actual time grid')
    cur=inputs['history'][:,:,-1];v0=cur[...,4:6].norm(dim=-1);cohort=inputs['actor_mask']&(cur[...,9]==1)&(inputs['category'][...,0]==1)&(v0>=1);cohort=cohort.clone();cohort[:,0]=False
    safe=torch.where(valid[...,None],target,cur[:,:,None,:2]);delta=actual_dt[:,-1]-actual_dt[:,-6];chord=(safe[:,:,-1]-safe[:,:,-6]).norm(dim=-1)/delta[:,None];path=safe[:,:,-6:].diff(dim=-2).norm(dim=-1).sum(-1)/delta[:,None]
    mask=cohort&valid[:,:,-6:].all(-1);return dict(cohort=cohort,mask=mask,chord=chord,polyline=path,initial=v0,chord_drop=chord<=v0-1,polyline_drop=path<=v0-1)
