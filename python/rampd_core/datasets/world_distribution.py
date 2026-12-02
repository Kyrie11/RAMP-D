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


def proposal_on_support(probabilities,marks,*,support_complete):
    """Proposal only: categories not represented by enumerated worlds retain an
    explicit mass diagnostic. A zero statistical weight is NOT a hard exclusion.
    When support is incomplete, do not condition away unrepresented mass.
    """
    if type(support_complete) is not bool:raise ValueError('support completeness evidence')
    q=tuple(float(x) for x in probabilities);marks=tuple(marks)
    if not q or not marks or any(not math.isfinite(x) or x<0 for x in q) or not math.isclose(sum(q),1,rel_tol=1e-6,abs_tol=1e-8) or any(type(x) is not int or not 0<=x<len(q) for x in marks):raise ValueError('mark proposal contract')
    # Normalize tiny arithmetic drift only. Support depends on identities,
    # never on whether a particular world has positive soft weight.
    q=tuple(x/sum(q) for x in q);allowed=set(marks);mass=sum(q[i] for i in allowed);missing=sum(q[i] for i in range(len(q)) if i not in allowed)
    return dict(allowed_marks=sorted(allowed),unrepresented_mass=missing,proposed_mark_probabilities=[q[i]/mass if i in allowed else 0. for i in range(len(q))] if support_complete and mass>0 else None,status='CONDITIONAL_PROPOSAL_ONLY' if support_complete and mass>0 else 'UNKNOWN_INCOMPLETE_OR_ZERO_MASS',hard_support_unchanged=True)


def coupled_mark_mass(event,observation,weights):
    """Return the exact empirical joint mark table and the independent product's
    mass on absent combinations. Enumerated world support includes zero weight
    worlds. Inputs are hypothetical marks from the SAME world path.
    """
    from collections import defaultdict
    e,o,w=tuple(event),tuple(observation),tuple(weights)
    if not e or len(e)!=len(o) or len(e)!=len(w) or any(type(i) is not int or i<0 for i in e+o) or any(not math.isfinite(float(p)) or p<0 for p in w) or not math.isclose(float(sum(w)),1,rel_tol=1e-8,abs_tol=1e-10):raise ValueError('coupled mark roster')
    joint=defaultdict(float);a=defaultdict(float);b=defaultdict(float)
    for i,j,p in zip(e,o,w):joint[i,j]+=float(p);a[i]+=float(p);b[j]+=float(p)
    unsupported=sum(p*q for i,p in a.items() for j,q in b.items() if (i,j) not in joint)
    return dict(joint=dict(joint),independent_unsupported_mass=unsupported,world_support_size=len(e))


def partial_coupled_mark_mass(paths, *, unknown_mass, support_complete=False):
    """Subprobability joint proposal on generated paths. No conditioning away
    missing mass. A residual is supplied by the proposal generator, not inferred
    from products of auxiliary head marginals. Zero-weight worlds remain listed.
    """
    if type(support_complete) is not bool or unknown_mass is not None and (not math.isfinite(unknown_mass) or not 0<=unknown_mass<=1):raise ValueError('unknown mass/completeness')
    ids=set();joint={};event={};observation={};total=unknown_mass or 0.
    for path in paths:
        if set(path)!={'world_id','event','observation','weight'}:raise ValueError('path contract')
        i,e,o,p=(path[k] for k in ('world_id','event','observation','weight'))
        if not isinstance(i,str) or not i or i in ids or any(type(v) is not int or v<0 for v in (e,o)) or not math.isfinite(p) or not 0<=p<=1:raise ValueError('path identity or mass')
        ids.add(i);total+=p;joint[e,o]=joint.get((e,o),0.)+p;event[e]=event.get(e,0.)+p;observation[o]=observation.get(o,0.)+p
    if unknown_mass is None:
        if total>1.+1e-9:raise ValueError('represented mass exceeds one')
        return dict(joint=None,event=None,observation=None,relative_joint_scores=joint,unknown_mass=None,world_ids=sorted(ids),status='UNKNOWN_UNQUANTIFIED_MASS',hard_support_unchanged=True,formal_sc=False)
    if not math.isclose(total,1.,rel_tol=0,abs_tol=1e-9):raise ValueError('path mass plus residual must sum to one')
    return dict(joint=joint,event=event,observation=observation,unknown_mass=unknown_mass,world_ids=sorted(ids),status='UNKNOWN_INCOMPLETE_PROPOSAL' if unknown_mass>0 or not support_complete else 'CONDITIONAL_PROPOSAL_ONLY',hard_support_unchanged=True,formal_sc=False)
