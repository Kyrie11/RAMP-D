"""Soft first-crossing proposal. Does not change formal support/permission.
World context must be from candidate-generated hypotheses; logged future
annotations are accepted only by the separate offline diagnostic adapter.
"""
import math
import torch
from torch import nn

def hazard_log_mass(logits):
    """Bins [no crossing by H, first crossing at 1..H], stable log-space."""
    if logits.ndim<1 or logits.shape[-1]<1 or not torch.isfinite(logits).all():raise ValueError('hazard logits')
    wait=nn.functional.logsigmoid(-logits);prefix=torch.cumsum(wait,dim=-1)
    prev=torch.cat((torch.zeros_like(prefix[...,:1]),prefix[...,:-1]),dim=-1)
    return torch.cat((prefix[...,-1:],prev+nn.functional.logsigmoid(logits)),dim=-1)

def support_nll(logits,allowed):
    if allowed.dtype!=torch.bool or allowed.shape!=(*logits.shape[:-1],logits.shape[-1]+1) or not allowed.any(-1).all():raise ValueError('support mask')
    info=~allowed.all(-1);mass=hazard_log_mass(logits)
    if not info.any():return None,0
    return -torch.logsumexp(mass[info].masked_fill(~allowed[info],-torch.inf),dim=-1).mean(),int(info.sum())

class ResponseHazard(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def mix_world_crossing(worlds,*,unknown_mass,support_complete=False):
    """World distributions are subprobability weights, NOT normalized after
    dropping worlds. Caller supplies a separately justified residual mass.
    Returns bounds for the horizon crossing probability, not a safety bound."""
    if type(support_complete) is not bool or unknown_mass is not None and (not math.isfinite(unknown_mass) or not 0<=unknown_mass<=1):raise ValueError('unknown mass/completeness')
    ids=set();p=0.;total=unknown_mass or 0.
    for w in worlds:
        if set(w)!={'world_id','weight','crossing_probability','provenance'} or w['provenance']!='PROPOSED_WORLD_NOT_LOGGED_TRUTH' or not isinstance(w['world_id'],str) or not w['world_id'] or w['world_id'] in ids:raise ValueError('world source/identity')
        ids.add(w['world_id']);q,r=w['weight'],w['crossing_probability']
        if not all(math.isfinite(v) and 0<=v<=1 for v in (q,r)):raise ValueError('world probability')
        total+=q;p+=q*r
    if unknown_mass is None and total>1.+1e-9:raise ValueError('represented mass exceeds one')
    if unknown_mass is None:return dict(lower=0.,upper=1.,unknown_mass=None,status='UNKNOWN',hard_support_unchanged=True,formal_sc=False)
    if not math.isclose(total,1,rel_tol=0,abs_tol=1e-9):raise ValueError('mass must sum to one')
    return dict(lower=p,upper=min(1.,p+unknown_mass),unknown_mass=unknown_mass,status='UNKNOWN' if unknown_mass>0 or not support_complete else 'CONDITIONAL_PROPOSAL',hard_support_unchanged=True,formal_sc=False)
