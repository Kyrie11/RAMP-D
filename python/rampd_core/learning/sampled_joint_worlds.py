"""Statistical Monte Carlo of a finite factorized proposal pushed through feedback.
Sample frequencies estimate the proposal law, NOT exact atom probabilities,
NOT missing-world mass and NEVER the independent verifier's support.
"""
from collections import Counter
import math
import torch
from .persistent_actor_modes import materialize_top_worlds
from .trajectory_response_mass import trajectory_first_hit_mass

@torch.no_grad()
def sample_joint_assignments(pred,*,draws=64,seed=7):
    if type(draws) is not int or draws<1 or type(seed) is not int or pred['xy'].shape[0]!=1:raise ValueError('sampling settings')
    sl=pred['scene_logits'][0].detach().double().cpu();lp=pred['local_log_weights'][0].detach().double().cpu();K,A,L=lp.shape
    if sl.shape!=(K,) or not torch.isfinite(sl).all() or torch.isnan(lp).any() or torch.isposinf(lp).any() or not torch.allclose(lp.logsumexp(-1),torch.zeros_like(lp[...,0]),atol=2e-6,rtol=0):raise ValueError('sampling mass')
    gen=torch.Generator().manual_seed(seed);ks=torch.multinomial(sl.softmax(-1),draws,replacement=True,generator=gen);local=torch.multinomial(lp[ks].softmax(-1).reshape(draws*A,L),1,generator=gen).reshape(draws,A);counts=Counter((int(k),tuple(l)) for k,l in zip(ks.tolist(),local.tolist()))
    prop=materialize_top_worlds(pred,budget=len(counts),required=list(counts));ordered=[counts[(r['scene_mode'],r['local_modes'])] for r in prop['worlds']]
    if sum(ordered)!=draws:raise AssertionError('draw roster')
    return prop,dict(draws=draws,counts=ordered,assignments=[(r['scene_mode'],r['local_modes']) for r in prop['worlds']],seed=seed,empirical_weights=[x/draws for x in ordered],scope='IID_FINITE_PROPOSAL_DRAWS_NOT_ATOM_MASS')

@torch.no_grad()
def empirical_response(xy,anchor,sample,*,alpha=.05,assignments=None):
    if assignments is not None and list(assignments)!=sample.get('assignments'):raise ValueError('empirical atom identity/order mismatch')
    if not 0<alpha<1 or type(sample['draws']) is not int or sample['draws']<1 or len(sample['counts'])!=xy.shape[1] or any(type(n) is not int or n<=0 for n in sample['counts']) or sum(sample['counts'])!=sample['draws']:raise ValueError('empirical draw roster')
    w=torch.tensor([[x/sample['draws'] for x in sample['counts']]],device=xy.device,dtype=torch.float64)
    d=trajectory_first_hit_mass(xy.double(),anchor.double(),w,torch.zeros(1,device=xy.device,dtype=torch.float64));cdf=d['mass'][...,1:].cumsum(-1)
    # Union bound over all actor/time CDF events in this single fixed scene.
    # No guarantee across data-dependent candidate/model selection or real traffic.
    events=cdf.numel();radius=min(1.,math.sqrt(math.log(2*events/alpha)/(2*sample['draws'])))
    return dict(d,cdf=cdf,cdf_lower=(cdf-radius).clamp(min=0),cdf_upper=(cdf+radius).clamp(max=1),simultaneous_hoeffding_radius=radius,alpha=alpha,scope='EMPIRICAL_FINITE_PROPOSAL_CDF_ESTIMATE_ONLY',real_world_residual=None)
