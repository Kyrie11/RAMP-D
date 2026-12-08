"""Declared conditional REA branch: shared persistent world + response hazard.
The existing controller/geometry generates Event, Observation and Occupancy
from the very same motion world. Never attach this unit-step model to the
2-D WOMD decoder or treat private hypotheses as observed features.
"""
import torch
from torch import nn
from .response_hazard import ResponseHazard
from ..datasets.response_four_layer import PROFILES, configs, hypothesis_key
from ..datasets.joint_response_reference import rollout, IDS


def features(x,actor,profile):
    x=torch.as_tensor(x,dtype=torch.float32)
    if x.shape[-1]!=9 or actor not in (1,2,3) or not 0<=profile<len(PROFILES) or not torch.isfinite(x).all():raise ValueError('conditional feature contract')
    # Actor identity denotes the named declared role, not a transferable real ID.
    v=x.new_zeros((*x.shape[:-1],6));v[...,actor-1]=1;v[...,3+profile]=1
    return torch.cat((x,v),-1)


class ConditionalREAResponse(nn.Module):
    def __init__(self):
        super().__init__();self.hazard=ResponseHazard(15)
        # Public initial progress and known green schedule only. Shared across both candidates.
        self.world_prior=nn.Sequential(nn.Linear(5,24),nn.SiLU(),nn.Linear(24,24))
        nn.init.zeros_(self.world_prior[-1].weight);nn.init.zeros_(self.world_prior[-1].bias)
    def forward(self,x):return self.hazard(x)
    def weights(self,public):return self.world_prior(public).softmax(-1)
    def public_input(self,family):
        # In this narrow declared domain the initial public roster identifies the geometry family.
        return torch.tensor([-10-family%3,-16-family%3,-10-family//3,-16-family//3,(16 if family<6 else 19)],dtype=torch.float32)/45
    @torch.no_grad()
    def generate_world(self,configuration,wait,*,policy='neural',empirical=None):
        """configuration is a proposed world, never selected hidden truth.
        Same persistent profile used on all ticks. Controller supplies eligibility;
        after response starts, continue while eligible (declared rule only)."""
        profile=PROFILES.index(tuple(configuration['reaction']))
        def step(fs):
            if policy=='exact':raise RuntimeError('exact handled by reference')
            if policy=='immediate':return [True]*4
            if policy=='age':return [True]+[bool(empirical[0,0,round(f[0]*10)]>=.5 or f[1]) for f in fs[1:]]
            if policy=='profile_age':return [True]+[bool(empirical[profile+1,j,round(f[0]*10)]>=.5 or f[1]) for j,f in enumerate(fs[1:],1)]
            if policy!='neural':raise ValueError('response policy')
            x=torch.stack([features(f[:9],j,profile) for j,f in enumerate(fs[1:],1)])
            return [True]+[bool(q>=0 or f[1]) for q,f in zip(self(x),fs[1:])]
        return rollout(**configuration,wait=wait,policy=None if policy=='exact' else step)
    @torch.no_grad()
    def propose(self,family,wait,*,policy='neural',empirical=None):
        """Generate all 24 declared hypotheses and retain zero-mass atoms.
        No actual future observations or source-run identity required."""
        if type(family)!=int or not 0<=family<=8 or type(wait)!=int or wait not in (0,8):raise ValueError('declared initial query')
        weights=self.weights(self.public_input(family));worlds=[dict(hypothesis=hypothesis_key(c),weight=float(w),path=self.generate_world(c,wait,policy=policy,empirical=empirical)) for c,w in zip(configs(family),weights)]
        return dict(worlds=worlds,scope='DECLARED_INITIAL_CORRIDOR_PROPOSAL_ONLY',formal_sc=False,online_allowed=False,real_world_residual=None,hard_support_unchanged=True)
