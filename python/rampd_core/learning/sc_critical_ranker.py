"""Optional learned role-membership scorer and soft coverage ranking.
Inputs must be hypothetical path/context features at a public planning anchor.
The role Teacher is separate, offline. Ranking never filters verifier support.
"""
import math
import torch
from torch import nn


class CriticalRoleScorer(nn.Module):
    def __init__(self,world_dim,query_dim,width=32):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(world_dim+query_dim,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,worlds,queries):
        # Per anchor: W candidate world embeddings, Q task/history/role queries.
        if worlds.ndim!=2 or queries.ndim!=2 or not len(worlds) or not len(queries):raise ValueError('feature roster')
        return self.net(torch.cat((worlds[:,None,:].expand(-1,len(queries),-1),queries[None,:,:].expand(len(worlds),-1,-1)),dim=-1)).squeeze(-1)


def role_membership_loss(logits,membership,known):
    # Every interchangeable witness is positive; unknown cells masked. No
    # negative label merely because a minimal-cover tie selected another world.
    if logits.shape!=membership.shape or known.shape!=logits.shape or membership.dtype!=torch.bool or known.dtype!=torch.bool:raise ValueError('role label shape')
    if not known.any():return None,0
    return nn.functional.binary_cross_entropy_with_logits(logits[known],membership[known].to(logits.dtype)),int(known.sum())


def rank_expected_coverage(world_ids,role_probabilities,*,role_weights=None,mandatory=()):
    """Greedy soft coverage heuristic. Product is a scoring surrogate, not a
    joint probability independence assertion. Return a FULL permutation.
    Mandatory identities (coverage/CEGAR) stay first; no deletion anywhere.
    """
    ids=list(world_ids);p=torch.as_tensor(role_probabilities,dtype=torch.float64).detach().cpu()
    if not ids or len(set(ids))!=len(ids) or p.ndim!=2 or p.shape[0]!=len(ids) or not p.shape[1] or not torch.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('role probability roster')
    w=torch.ones(p.shape[1],dtype=p.dtype) if role_weights is None else torch.as_tensor(role_weights,dtype=p.dtype).detach().cpu()
    if w.shape!=(p.shape[1],) or not torch.isfinite(w).all() or (w<0).any():raise ValueError('role weights')
    order=list(mandatory)
    if len(set(order))!=len(order) or not set(order)<=set(ids):raise ValueError('mandatory roster')
    remaining=[i for i,v in enumerate(ids) if v not in order];uncovered=torch.ones_like(w)
    for v in order:uncovered*=1-p[ids.index(v)]
    while remaining:
        i=max(remaining,key=lambda j:(float((w*uncovered*p[j]).sum()),-j));remaining.remove(i);order.append(ids[i]);uncovered*=1-p[i]
    return dict(order=order,hard_support=list(ids),formal_sc=False,scope='SOFT_ROLE_COVERAGE_RANKING_ONLY')
