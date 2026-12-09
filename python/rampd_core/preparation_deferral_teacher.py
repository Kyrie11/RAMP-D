"""Exact restricted continuous-time decision vs start teacher.

Declared safe staging, one irreversible route commitment, bounded preparation
with safe holding after preparation, a common scheduled start for the current
information cell, and one exact public receipt per world. No physical tube or
unrestricted continuous-policy claim. After commitment the schedule cannot
use additional observations. All clocks are rational and boundaries closed.
"""
from fractions import Fraction as Q
from functools import lru_cache


def solve(g, prep, anchor=Q(0), support=None):
    B=tuple(g.root if support is None else support);anchor=Q(anchor)
    if not B or len(set(B))!=len(B) or not set(B)<=set(g.root) or not 0<=anchor<=g.task.deadline or len(g.groups(B,anchor))!=1:
        raise ValueError('one current public cell required')
    keys={(i,a) for i in g.root for a in g.task.allowed_routes}
    if set(prep)!=keys or any(len(v)!=2 or not all(isinstance(x,Q) for x in v) or not 0<=v[0]<=v[1] for v in prep.values()):raise ValueError('complete preparation interval roster required')
    end=g.task.deadline
    def options(C):
        result={}
        for a in g.task.allowed_routes:
            rr=[next((r for r in g.worlds[i].routes if r.name==a),None) for i in C]
            if any(r is None for r in rr):continue
            lo=max(r.open for r in rr);hi=min(min(r.close-r.traversal,end-r.traversal-r.tail) for r in rr);p=max(prep[i,a][1] for i in C)
            if lo<=hi and hi>=p:result[a]=(lo,hi,p,hi-p)
        return result
    def next_event(C,t):
        return min((g.worlds[i].receipt for i in C if g.worlds[i].receipt is not None and t<g.worlds[i].receipt<=end),default=None)
    @lru_cache(None)
    def latest(C,t):
        # A common commitment/schedule remains legal even if a later message
        # arrives before the selected decision; ignoring it is nonanticipative.
        d=max((v[3] for v in options(C).values() if v[3]>=t),default=None)
        e=next_event(C,t)
        if e is not None:
            ds=[latest(S,e) for S in g.groups(C,e)]
            if all(v is not None for v in ds):
                z=min(ds);d=z if d is None else max(d,z)
        return d
    d=latest(B,anchor)
    # Independent forward calendar + backward viability, including every possible
    # U_i-P_j crossing and all receipt events. Midpoints detect interior mistakes.
    grid={anchor,end}
    for i in B:
        w=g.worlds[i]
        if w.receipt is not None:grid.add(w.receipt)
        for r in w.routes:
            u=min(r.close-r.traversal,end-r.traversal-r.tail);grid.update((r.open,u))
            for j in B:
                if (j,r.name) in prep:grid.add(u-prep[j,r.name][1])
    grid=sorted(t for t in grid if anchor<=t<=end);grid=sorted(set(grid)|{(a+b)/2 for a,b in zip(grid,grid[1:])});tab={}
    for k in reversed(range(len(grid))):
        t=grid[k]
        for C in g.groups(B,t):
            common=False
            for a in g.task.allowed_routes:
                rr=[next((r for r in g.worlds[i].routes if r.name==a),None) for i in C]
                if any(r is None for r in rr):continue
                # Independent interval intersection using per-world lower/upper inequalities.
                low=max(max(r.open,t+prep[i,a][1]) for i,r in zip(C,rr));high=min(min(r.close-r.traversal,end-r.traversal-r.tail) for r in rr)
                common|=low<=high
            tab[t,C]=common or k+1<len(grid) and all(tab[grid[k+1],S] for S in g.groups(C,grid[k+1]))
    ref=max((t for t in grid if all(tab[t,C] for C in g.groups(B,t))),default=None)
    if ref!=d:raise AssertionError('independent continuous event partition disagreement')
    # Exact forced-wait witness at the computed supremum. Decisions and scheduled
    # starts after that instant are chosen solely using the public information cell.
    def policy(C,t):
        for a,(lo,hi,p,u) in sorted(options(C).items()):
            if t<=u:return dict(time=str(t),route=a,start=str(max(lo,t+p)),support=list(C))
        e=next_event(C,t)
        if e is None:raise AssertionError('missing dispatch witness')
        return dict(time=str(t),wait_until=str(e),branches=[policy(S,e) for S in g.groups(C,e)],support=list(C))
    witness=None
    if d is not None:
        witness=[policy(C,d) for C in g.groups(B,d)]
        def replay(i,nodes):
            # Verify unique public branch, rational clocks, prep and all route constraints.
            hits=[n for n in nodes if i in n['support']]
            if len(hits)!=1:raise AssertionError('policy coverage')
            n=hits[0];t=Q(n['time'])
            if t<d:raise AssertionError('early commitment')
            if 'wait_until' in n:
                if Q(n['wait_until'])<=t:raise AssertionError('bad wait')
                return replay(i,n['branches'])
            a=n['route'];s=Q(n['start']);r=next(r for r in g.worlds[i].routes if r.name==a)
            if s<t+prep[i,a][1] or s<r.open or s+r.traversal>r.close or s+r.traversal+r.tail>end:raise AssertionError('dispatch witness invalid')
            return t,s
        for i in B:replay(i,witness)
    return dict(viable=d is not None,latest_decision_s=None if d is None else str(d),remaining_decision_s=None if d is None else str(d-anchor),common_options={a:dict(start_interval_s=[str(v[0]),str(v[1])],preparation_upper_s=str(v[2]),latest_decision_s=str(v[3])) for a,v in options(B).items()},policy_at_bound=witness,independent_partition_points=len(grid),general_deferral=None,physical_margin=None,scope='EXACT_SAFE_STAGING_SINGLE_COMMITMENT_COMMON_SCHEDULE_WITH_BOUNDED_PREPARATION',formal_sc=False,training_allowed=False)
