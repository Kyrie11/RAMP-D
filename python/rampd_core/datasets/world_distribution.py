"""Candidate-conditioned joint paths in the declared finite response domain.
One persistent world per rollout; all heads marginalized from the same weights.
This is NOT a complete hard support for real traffic or a Native certificate.
"""
from fractions import Fraction as Q
from .joint_response_reference import IDS, rollout
from .split_manifest import canonical_digest
from collections import Counter
import math

CONFIG=('family','wait','green','steps')
MARK={None:0,'RED':0,'A':1,'B':2}

def public_frame(frame):
    return (tuple(frame['state'][i] for i in IDS),frame['observed']['e'])

def first_mark(frames,k,h,head):
    if head not in ('event','observation') or type(k) is not int or type(h) is not int or not 0<=k<k+h<len(frames):raise ValueError('mark query')
    # Command changes include version, not just color. Distinguish this target
    # from permission or actual legal effectivity. Observation is Ego signal.
    def state(f):return (f['command']['version'],f['command']['direction']) if head=='event' else f['observed']['e']
    before=state(frames[k])
    for j in range(1,h+1):
        v=state(frames[k+j])
        if v!=before:return 1+3*(j-1)+MARK[v[1] if head=='event' else v]
    return 0

class JointWorldDistribution:
    """Exact finite reference with explicit fixed candidate and immutable paths.
    Not a learned hard-support exclusion rule; observations are exact simulator
    proxies. Future candidate changes require repropagation from current support.
    """
    def __init__(self,runs,prior=None):
        from copy import deepcopy
        self.runs=tuple(deepcopy(runs));n=len(self.runs)
        if not n:raise ValueError('empty support')
        if len({r['digest'] for r in self.runs})!=n:raise ValueError('duplicate world')
        for r in self.runs:
            if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('path digest')
            if len(r['frames'])!=r['steps']:raise ValueError('horizon')
            # Exact filtering is only for independently replayable declared paths.
            cfg={k:r[k] for k in ('family','wait','ack','release','reaction','green','steps')};cfg['initial_ack']=r.get('initial_ack',0)
            if r!=rollout(**cfg):raise ValueError('not an exact declared source path')
        for k in CONFIG:
            if len({r[k] for r in self.runs})!=1:raise ValueError('mixed candidate/context '+k)
        p=[Q(1,n)]*n if prior is None else list(map(Q,prior))
        if len(p)!=n or any(v<=0 for v in p):raise ValueError('positive prior')
        self.weights={i:v/sum(p) for i,v in enumerate(p)};self.k=-1
    def update(self,frame):
        k=self.k+1
        if k>=self.runs[0]['steps']:raise ValueError('prefix exhausted')
        self.k=k
        w={i:p for i,p in self.weights.items() if public_frame(self.runs[i]['frames'][k])==frame};z=sum(w.values())
        self.weights={i:p/z for i,p in w.items()} if z else {}
        return bool(w)
    def predict(self,h):
        if type(h) is not int or h<1 or self.k<0 or self.k+h>=self.runs[0]['steps']:raise ValueError('forecast horizon')
        if not self.weights:return None
        return marginalize(self.runs,self.k,h,self.weights)

def marginalize(runs,k,h,weights):
    if not runs or type(k) is not int or type(h) is not int or k<0 or h<1 or any(k+h>=len(r['frames']) for r in runs):raise ValueError('forecast horizon')
    if not weights or sum(weights.values())!=1 or any(p<=0 for p in weights.values()) or any(type(i) is not int or not 0<=i<len(runs) for i in weights):raise ValueError('normalized positive weights / world indices')
    event=[Q(0)]*(1+3*h);obs=event.copy();occ=[[Q(0)]*len(IDS) for _ in range(h)];permit=[[Q(0)]*3 for _ in range(h)]
    for w,p in weights.items():
        f=runs[w]['frames'];event[first_mark(f,k,h,'event')]+=p;obs[first_mark(f,k,h,'observation')]+=p
        for j in range(h):
            g=f[k+j+1];permit[j][MARK[g['permit']]]+=p
            for a,i in enumerate(IDS):occ[j][a]+=p*int(g['occupancy'][i])
    return dict(event=event,observation=obs,occupancy=occ,permission=permit,world_ids=[runs[w]['digest'] for w in weights],scope='DECLARED_FINITE_PREDICTION_NOT_SC')


def reaction_prior(runs,profiles):
    """Empirical persistent scene-response profile distribution, training only.
    Count independent source runs, not thousands of repeated time slices.
    """
    profiles=[tuple(p) for p in profiles]
    if not profiles or len(set(profiles))!=len(profiles):raise ValueError('profiles')
    counts=Counter()
    for r in runs:
        if r['family']>=6:raise ValueError('validation in prior fitting')
        p=tuple(r['reaction'])
        if p not in profiles:raise ValueError('unregistered profile')
        counts[p]+=1
    return {p:Q(counts[p]+1,sum(counts.values())+len(profiles)) for p in profiles}
