"""Exact finite hypothesis reference for the DECLARED four-car corridor only.
Hypotheses are a declared prior, not actual hidden scenario labels. No safety authorization.
"""
from .shared_resource_scenario import simulate,ROSTER
from .shared_resource_labels import SIGNAL
from functools import lru_cache

# This is the published pilot hypothesis family, not an estimate of road behavior.
LATENT_PROFILES=((0,1,None),(12,3,(3,0,2,1)))

def public_frame(frame):
    return tuple(frame['state'][i] for i in ROSTER),frame['public']['e']['signal']

@lru_cache(None)
def hypothesis_runs(initial,green,clear,steps,initial_ack_support=(0,)):
    out=[]
    for seed in range(9):
        p=(-10-seed%3,-16-seed%3,-10-(seed//3)%3,-16-(seed//3)%3)
        if p!=initial:continue
        for wait,ack,delay in LATENT_PROFILES:
            for initial_ack in initial_ack_support:
                out.append(simulate(seed=seed,green_ticks=green,clearance_ticks=clear,steps=steps,ego_wait_ticks=wait,ack_delay_ticks=ack,release_delays=dict(zip(ROSTER,delay)) if delay else None,initial_ack_delay_ticks=initial_ack))
    return out

def prefix_reference(public_history, *, public_green,public_clear,steps=160,horizon=8,initial_ack_support=(0,)):
    """Only observed prefix + declared public protocol. Returns None if inconsistent.
    The complete observed prefix is stronger than the learned one-step features.
    All probabilities conditional on the explicitly declared latent grid.
    """
    if not isinstance(initial_ack_support,tuple) or not initial_ack_support or len(set(initial_ack_support))!=len(initial_ack_support) or any(type(x) is not int or x<0 for x in initial_ack_support):raise ValueError('declared ACK support')
    if not public_history or len(public_history)+horizon>steps:raise ValueError('prefix/horizon')
    k=len(public_history)-1;support=[]
    for r in hypothesis_runs(tuple(public_history[0][0]),public_green,public_clear,steps,initial_ack_support):
        if all(public_frame(g)==f for g,f in zip(r['frames'],public_history)):support.append(r)
    if not support:return None
    counts={h:[0]*(1+3*horizon) for h in ('event','observation')};occ=[[0]*4 for _ in range(horizon)];aware=[0]*4
    for r in support:
        f=r['frames'];signal=f[k]['public']['e']['signal'];event=next((j for j in range(1,horizon+1) if f[k+j]['controller']['command']!=f[k+j-1]['controller']['command']),0);obs=next((j for j in range(1,horizon+1) if f[k+j]['public']['e']['signal']!=signal),0)
        for h,t,c in [('event',event,f[k+event]['controller']['command']['direction']),('observation',obs,f[k+obs]['public']['e']['signal'])]:counts[h][0 if t==0 else 1+3*(t-1)+SIGNAL[c]]+=1
        for j in range(horizon):
            for a,i in enumerate(ROSTER):occ[j][a]+=int(f[k+j+1]['occupancy'][i])
        for a,i in enumerate(ROSTER):aware[a]+=int(f[k]['public'][i]['signal']==ROSTER[i])
    n=len(support);return dict(event=[x/n for x in counts['event']],observation=[x/n for x in counts['observation']],occupancy=[[x/n for x in row] for row in occ],awareness=[x/n for x in aware],support_count=n,formal_sc=False)
