"""Nominal paired first-mark probabilities and explicit hypothesis binding.
Does not infer a full protocol clock path or modify independent support.
"""
from collections import defaultdict
import math
import torch
from torch import nn

class MarkCoupling(nn.Module):
    def __init__(self,d,m):
        super().__init__();self.m=m;self.context=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,16));self.embedding=nn.Embedding(m,16);self.delta=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,m));nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
    def forward(self,x,elog,olog):
        n=len(x);z=self.context(x)[:,None].expand(-1,self.m,-1);e=self.embedding.weight[None].expand(n,-1,-1);q=(olog[:,None,:]+self.delta(torch.cat((z,e),-1))).log_softmax(-1)
        return elog[:,:,None]+q


def bind_mark_masses(probabilities,hypotheses):
    """Only statistical allocation to an independently supplied roster.
    Rows: (world_id,event_mark,observation_mark,within_pair_weight).
    Weights must explicitly sum to 1 within each represented pair. Missing
    pairs remain residual; no renormalization, pruning, or fabricated clocks.
    """
    p=torch.as_tensor(probabilities,dtype=torch.float64).detach().cpu()
    if p.ndim!=2 or p.shape[0]!=p.shape[1] or not torch.isfinite(p).all() or (p<0).any() or abs(float(p.sum())-1)>1e-6:raise ValueError('paired probability mass')
    pairs=defaultdict(list);ids=set();m=p.shape[0]
    for w,e,o,q in hypotheses:
        if not isinstance(w,str) or not w or w in ids or type(e)!=int or type(o)!=int or not(0<=e<m and 0<=o<m) or not math.isfinite(q) or q<0:raise ValueError('hypothesis identity or weight')
        ids.add(w);pairs[e,o].append((w,q))
    if not ids:raise ValueError('empty hypothesis roster')
    masses={}
    for k,items in pairs.items():
        if abs(math.fsum(q for _,q in items)-1)>1e-9:raise ValueError('within-pair allocation')
        for w,q in items:masses[w]=float(p[k])*q
    represented=math.fsum(masses.values());residual=math.fsum(float(p[e,o]) for e in range(m) for o in range(m) if (e,o) not in pairs)
    if abs(represented+residual-1)>1e-6:raise ValueError('mass conservation')
    return dict(mass_by_world=masses,represented_mass=represented,residual=residual,scope='NOMINAL_FIRST_MARK_MASS_NOT_FULL_CLOCK_OR_SAFETY',support_update_allowed=False,online_allowed=False)
