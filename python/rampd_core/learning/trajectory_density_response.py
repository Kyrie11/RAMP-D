"""First sampled displacement crossing under the existing *density* contract.
The old fixed-scale likelihood assumes conditional independence across future
knots given a scene mode. Integrating it is a diagnostic, not a physical path
sampler or a calibrated estimate of world residual. Disk quadrature in float64.
"""
import math
import numpy as np
import torch


def disk_probability(xy, anchor, *, radius=.5, sigma=1., family='radial_laplace', order=24):
    """Return P(||X-anchor||<radius) for each conditional location mean.
    Rotational symmetry reduces the integral to a disk centered at the anchor.
    `xy` [...,2], `anchor` broadcastable [...,2]. Numerical estimate, not bound.
    """
    if family not in ('gaussian','radial_laplace') or not all(math.isfinite(t) and t>0 for t in (radius,sigma)) or type(order) is not int or not 8<=order<=128: raise ValueError('density parameters')
    if xy.shape[-1]!=2 or anchor.shape[-1]!=2 or not torch.isfinite(xy).all() or not torch.isfinite(anchor).all(): raise ValueError('coordinate contract')
    d=(xy.double()-anchor.double()).norm(dim=-1)
    nodes,weights=np.polynomial.legendre.leggauss(order); r=torch.as_tensor((nodes+1)*radius/2,device=d.device); wr=torch.as_tensor(weights*radius/2,device=d.device)
    # Uniform periodic angular rule; symmetry allows integrating on [0,pi].
    theta=(torch.arange(2*order,device=d.device,dtype=torch.float64)+.5)*math.pi/(2*order)
    # Keep memory bounded for large factual caches.
    out=[]
    for chunk in d.flatten().split(1024):
        sq=(chunk[:,None,None]-r[None,:,None]).square()+2*chunk[:,None,None]*r[None,:,None]*(1-theta.cos()[None,None,:])
        energy=sq/(2*sigma*sigma) if family=='gaussian' else sq.clamp_min(0).sqrt()/sigma
        p=(torch.exp(-energy).mean(-1)*r*wr).sum(-1)/(sigma*sigma)
        out.append(p)
    p=torch.cat(out).reshape(d.shape) if out else d.clone()
    if (p<0).any() or (p>1+1e-8).any(): raise ValueError('quadrature probability outside range')
    return p.clamp(max=1.)


def density_first_hit(pred,anchor,*,radius=.5,sigma=1.,family='radial_laplace',order=24):
    """Exact factorization in the declared independent-knot density, numerical
    disk integrals. Mix *distributions* after computing per-mode survival.
    """
    xy=pred['xy']; logits=pred['logits']
    if xy.ndim!=5 or anchor.shape!=(xy.shape[0],xy.shape[2],2) or logits.shape!=xy.shape[:2] or not torch.isfinite(logits).all(): raise ValueError('density roster')
    p=disk_probability(xy,anchor[:,None,:,None,:],radius=radius,sigma=sigma,family=family,order=order)
    s=p.cumprod(-1); prefix=torch.cat((torch.ones_like(s[...,:1]),s[...,:-1]),-1)
    bins=torch.cat((s[...,-1:],prefix*(1-p)),-1)
    mass=(bins*logits.double().softmax(-1)[:,:,None,None]).sum(1)
    return dict(mass=mass,per_mode=bins,scope='INDEPENDENT_KNOT_DENSITY_DIAGNOSTIC_NOT_PHYSICAL_WORLD',world_residual=None,formal_sc=False)
