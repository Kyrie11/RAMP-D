"""Exact partial collision-margin teacher for declared affine axis-aligned boxes.
Not a full SafeTube margin; no road, dynamics, friction or rule authorization.
"""
from fractions import Fraction as Q
from itertools import combinations


def affine_separating_margin(a0,a1,b0,b1):
    """min_{t in [0,1]} max(axis signed gaps). Positive = separated throughout.
    Values exact for affine box coordinates; a nonpositive minimum indicates
    closed-set contact. This is not Euclidean signed distance for penetration.
    """
    boxes=[tuple(Q(x) for x in a) for a in (a0,a1,b0,b1)]
    if any(len(a)!=4 or a[0]>=a[2] or a[1]>=a[3] for a in boxes):raise ValueError('box geometry')
    a0,a1,b0,b1=boxes
    def gaps(a,b):return (a[0]-b[2],b[0]-a[2],a[1]-b[3],b[1]-a[3])
    g0,g1=gaps(a0,b0),gaps(a1,b1);lines=[(a,b-a) for a,b in zip(g0,g1)];times={Q(0),Q(1)}
    for (p,m),(q,n) in combinations(lines,2):
        if m!=n:
            t=(q-p)/(m-n)
            if 0<=t<=1:times.add(t)
    value,t=min((max(a+b*t for a,b in lines),t) for t in times)
    return value,t


def shared_collision_margin(run):
    from .datasets.shared_resource_scenario import audit,_boxes
    from .finite_joint_reference import contact
    report=audit(run)
    if not report['ok']:raise ValueError('source run failed ledger audit')
    best=None;checks=0;touches=0
    for f in run['frames']:
        a,b=_boxes(f['state']),_boxes(f['next_state'])
        for i,j in combinations(a,2):
            m,t=affine_separating_margin(a[i],b[i],a[j],b[j]);hit=contact(a[i],b[i],a[j],b[j]) is not None
            if (m<=0)!=hit:raise ValueError('independent contact/margin disagreement')
            checks+=1;touches+=hit
            if best is None or m<best[0]:best=(m,f['tick'],i,j,t)
    return dict(family=run['family_id'],run_digest=run['digest'],pair_slabs=checks,contact_slabs=touches,collision_axis_margin_m=str(best[0]),witness_tick=best[1],witness_actors=list(best[2:4]),witness_fraction=str(best[4]),scope='EXACT_DECLARED_AFFINE_COLLISION_COMPONENT_ONLY',physical_margin=None,formal_sc=False,training_allowed=False)
