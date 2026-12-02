"""Derive sampled first-hit mass from the SAME joint trajectory modes.
A differentiable mixture-weight auxiliary, not a differentiable geometric
certificate. No independent hazard factor is multiplied into realized paths.
Mode completeness and residual mass must be supplied by the proposal caller.
"""
import math
import torch


def trajectory_first_hit_mass(xy,anchor,weights,residual,*,threshold=.5):
    """xy [B,K,A,H,2], anchor [B,A,2], weights [B,K], residual [B].
    Return shared-mode hit bins [B,K,A], subprobability masses [B,A,H+1],
    and horizon crossing range. Bin 0 means no *sampled* hit in H.
    Finite predicted states required; no actual hidden state is an input.
    The threshold operation is nondifferentiable; gradients reach weights only.
    """
    if xy.ndim!=5 or xy.shape[-1]!=2 or any(n<1 for n in xy.shape[:-1]) or anchor.shape!=(xy.shape[0],xy.shape[2],2) or weights.shape!=xy.shape[:2] or residual.shape!=(xy.shape[0],):raise ValueError('mode/actor/time roster')
    if not math.isfinite(threshold) or threshold<=0 or any(not torch.is_floating_point(z) or not torch.isfinite(z).all() for z in (xy,anchor,weights,residual)) or (weights<0).any() or (residual<0).any() or not torch.allclose(weights.sum(1)+residual,torch.ones_like(residual),atol=1e-6,rtol=0):raise ValueError('state or probability mass')
    H=xy.shape[-2];hit=(xy-anchor[:,None,:,None,:]).norm(dim=-1)>=threshold;times=torch.arange(1,H+1,device=xy.device)
    bins=torch.where(hit,times,H+1).min(dim=-1).values;bins=torch.where(bins==H+1,0,bins)
    m=weights.new_zeros((xy.shape[0],xy.shape[2],H+1));m=m.scatter_add(2,bins.transpose(1,2),weights[:,None,:].expand(-1,xy.shape[2],-1))
    lower=m[:,:,1:].sum(-1);upper=(lower+residual[:,None]).clamp(max=1)
    return dict(hit_bins=bins,mass=m,horizon_lower=lower,horizon_upper=upper,formal_sc=False)


def allowed_mass_range(mass,allowed,residual):
    """Known represented mass and residual possibility for each actor label.
    If every bin is allowed, all residual mass satisfies that label too.
    If represented mass is zero for a known target, report the coverage gap;
    do not clip and silently convert it into a supervised truth.
    """
    if mass.ndim!=3 or allowed.shape!=mass.shape or allowed.dtype!=torch.bool or not allowed.any(-1).all() or residual.shape!=mass.shape[:1] or not torch.isfinite(mass).all() or not torch.isfinite(residual).all() or (mass<0).any() or (residual<0).any() or not torch.allclose(mass.sum(-1)+residual[:,None],torch.ones_like(mass[:,:,0]),atol=1e-6,rtol=0):raise ValueError('mass/allowed roster')
    known=(mass*allowed).sum(-1);lo=known+residual[:,None]*allowed.all(-1);hi=(known+residual[:,None]).clamp(max=1)
    return dict(lower=lo,upper=hi,informative=~allowed.all(-1),zero_represented=(known==0)&~allowed.all(-1),formal_sc=False)
