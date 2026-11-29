"""Exact conditional finite protocol belief for declared shared corridor.
All candidate controls and public protocol settings are explicit; latent delay
hypotheses are supplied before observation. No access to realized future labels.
"""
from itertools import product
from fractions import Fraction
from .shared_resource_scenario import simulate,ROSTER
from .public_protocol_reference import public_frame
from .shared_resource_labels import SIGNAL


def declared_hypotheses(seed, *, ego_wait_ticks, green_ticks=16, clearance_ticks=2, ack_support=(1,3), initial_support=(0,2,5,8), release_support=((0,0,0,0),(3,0,2,1))):
    # Candidate ego wait is fixed, not inferred as an exogenous hidden variable.
    runs=[]
    for ack,initial,release in product(ack_support,initial_support,release_support):
        r=simulate(seed=seed,ego_wait_ticks=ego_wait_ticks,green_ticks=green_ticks,clearance_ticks=clearance_ticks,ack_delay_ticks=ack,initial_ack_delay_ticks=initial,release_delays=dict(zip(ROSTER,release)))
        runs.append(r)
    if not runs or len({r['digest'] for r in runs})!=len(runs):raise ValueError('empty or duplicate hypothesis grid')
    return runs


class PrefixBelief:
    def __init__(self,runs,prior=None):
        self.runs=tuple(runs);n=len(runs)
        if not n or len({r['digest'] for r in runs})!=n:raise ValueError('hypothesis roster')
        if len({len(r['frames']) for r in runs})!=1:raise ValueError('horizon mismatch')
        for key in ('seed','ego_wait_ticks','green_ticks','clearance_ticks','steps'):
            if len({r[key] for r in runs})!=1:raise ValueError('mixed public context or ego candidate: '+key)
        prior=[Fraction(1,n)]*n if prior is None else [Fraction(p) for p in prior]
        if len(prior)!=n or any(p<=0 for p in prior):raise ValueError('positive declared prior required')
        self.weights={i:p/sum(prior) for i,p in enumerate(prior)};self.k=-1
    def update(self,observed):
        k=self.k+1
        if k>=len(self.runs[0]['frames']):raise ValueError('prefix exhausted')
        kept={i:p for i,p in self.weights.items() if public_frame(self.runs[i]['frames'][k])==observed}
        self.k=k;z=sum(kept.values());self.weights={i:p/z for i,p in kept.items()} if z else {}
        return len(self.weights)
    def predict(self,horizon=8):
        k=self.k
        if k<0 or type(horizon) is not int or horizon<1 or k+horizon>=len(self.runs[0]['frames']):raise ValueError('prediction horizon')
        if not self.weights:return None
        out={h:[Fraction(0)]*(1+3*horizon) for h in ('event','observation')};aware=[Fraction(0)]*len(ROSTER);occ=[[Fraction(0)]*len(ROSTER) for _ in range(horizon)]
        for i,p in self.weights.items():
            f=self.runs[i]['frames'];sig=f[k]['public']['e']['signal']
            e=next((j for j in range(1,horizon+1) if f[k+j]['controller']['command']!=f[k+j-1]['controller']['command']),0)
            o=next((j for j in range(1,horizon+1) if f[k+j]['public']['e']['signal']!=sig),0)
            for head,t,mark in [('event',e,f[k+e]['controller']['command']['direction']),('observation',o,f[k+o]['public']['e']['signal'])]:out[head][0 if not t else 1+3*(t-1)+SIGNAL[mark]]+=p
            for a,actor in enumerate(ROSTER):
                aware[a]+=p*int(f[k]['public'][actor]['signal']==ROSTER[actor])
                for j in range(horizon):occ[j][a]+=p*int(f[k+j+1]['occupancy'][actor])
        return dict(event=list(map(float,out['event'])),observation=list(map(float,out['observation'])),awareness=list(map(float,aware)),occupancy=[list(map(float,r)) for r in occ],support=tuple(self.weights),formal_sc=False)
