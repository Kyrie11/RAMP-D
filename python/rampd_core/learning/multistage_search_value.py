"""Finite certificate-discovery cost, not probability of real task viability."""
from collections import defaultdict
from functools import lru_cache
import math


def minimum_bundle(task,support,costs,offset=0):
    """Exact min SUM of nonnegative per-world/path costs over nonanticipative
    policies from this finite path table. Each checked cell occurs once.
    costs may represent unit future checks (offline) or heuristic estimated
    costs (online); a missing cell is unavailable in this calculation only.
    """
    H=task['horizon'];support=tuple(support);index=defaultdict(set);table={}
    if not support or len(set(support))!=len(support):raise ValueError('support')
    for (w,path),c in costs.items():
        p=tuple(tuple(u) for u in path)
        if w not in support or len(p)!=H-offset or not math.isfinite(c) or c<0:raise ValueError('cost contract')
        table[w,p]=c
        for j,u in enumerate(p):index[w,p[:j]].add(u)
    @lru_cache(None)
    def rec(group,prefix):
        k=len(prefix)
        if k==H-offset:
            if any((w,prefix) not in table for w in group):return None
            return sum(table[w,prefix] for w in group),{w:prefix for w in group}
        acts=set.intersection(*(index[w,prefix] for w in group));choices=[]
        branch=defaultdict(list)
        for w in group:branch[task['worlds'][w]['observations'][offset+k]].append(w)
        for u in sorted(acts):
            cs=[rec(tuple(ws),prefix+(u,)) for ws in branch.values()]
            if any(c is None for c in cs):continue
            choices.append((sum(c[0] for c in cs),{w:p for c in cs for w,p in c[1].items()}))
        return min(choices,key=lambda x:x[0]) if choices else None
    r=rec(support,());return r


def budget_selector(task,support,penalties,offset=0):
    """Choose an unfinished optimistic compatible bundle, accounting for known
    PASS and the approximate cost of untested cells. Non-PASS is unavailable
    for this fixed verifier's certificate-discovery heuristic, not physical FAIL.
    Never removes cells from the actual verification roster.
    """
    def choose(remaining,observed):
        passed={(w,p) for w,p,s in observed if s=='PASS'};remaining=tuple(remaining)
        costs={c:0. for c in passed};costs.update({c:1.+max(0.,penalties[c]) for c in remaining});result=minimum_bundle(task,support,costs,offset)
        if result:
            selected=[(w,p) for w,p in result[1].items() if (w,p) in remaining]
            if selected:return min(selected,key=lambda c:(penalties[c],remaining.index(c)))
        return remaining[0]
    return choose


def discovery_targets(task,support,verdicts,observed,offset=0):
    """Offline actual-verifier table -> exact remaining cell count to ANY
    discoverable certificate. Not a safety label, not a total time estimate.
    Only available if the complete candidate table contains a PASS policy.
    """
    passed={c for c in observed if verdicts[c]=='PASS'}
    good={c:(0. if c in passed else 1.) for c,v in verdicts.items() if v=='PASS'}
    base=minimum_bundle(task,support,good,offset)
    if base is None:return None,{}
    n=int(base[0]);out={}
    for c,v in verdicts.items():
        if c in observed:continue
        costs=dict(good)
        if v=='PASS':costs[c]=0.
        q=minimum_bundle(task,support,costs,offset);m=int(q[0]);out[c]=dict(remaining_before=n,remaining_after=m,discovery_progress=n-m,certificate_after=m==0,verifier_status=v)
    return n,out
