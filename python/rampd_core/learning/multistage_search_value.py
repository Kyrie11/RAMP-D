"""Finite certificate-discovery cost, not probability of real task viability."""
from collections import defaultdict
from functools import lru_cache
import math


def minimum_bundle(task,support,costs,offset=0,*,all_minimizers=False):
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
            return sum(table[w,prefix] for w in group),{w:prefix for w in group},frozenset((w,prefix) for w in group) if all_minimizers else frozenset()
        acts=set.intersection(*(index[w,prefix] for w in group));choices=[]
        branch=defaultdict(list)
        for w in group:branch[task['worlds'][w]['observations'][offset+k]].append(w)
        for u in sorted(acts):
            cs=[rec(tuple(ws),prefix+(u,)) for ws in branch.values()]
            if any(c is None for c in cs):continue
            choices.append((sum(c[0] for c in cs),{w:p for c in cs for w,p in c[1].items()},frozenset().union(*(c[2] for c in cs)) if all_minimizers else frozenset()))
        if not choices:return None
        best=min(choices,key=lambda x:x[0])
        if all_minimizers:best=(best[0],best[1],frozenset().union(*(c[2] for c in choices if c[0]==best[0])))
        return best
    r=rec(support,());return r if all_minimizers or r is None else r[:2]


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
    base=minimum_bundle(task,support,good,offset,all_minimizers=True)
    if base is None:return None,{}
    n=int(base[0]);out={}
    for c,v in verdicts.items():
        if c in observed:continue
        # Reducing a single unit-cost cell by one changes the integer optimum
        # iff that cell belongs to at least one original minimum-cost bundle.
        m=n-int(c in base[2]);out[c]=dict(remaining_before=n,remaining_after=m,discovery_progress=n-m,certificate_after=m==0,verifier_status=v)
    return n,out


def cache_budget_selector(task,support,penalties,offset=0,*,integration_weight=1.):
    """Heuristic cost-aware ordering; cached-prefix count is observed work state.
    Bundle costs are additive proxies (shared future prefix work may be counted
    twice). Never a global bound, nor a reduction of verification support.
    """
    if not math.isfinite(integration_weight) or integration_weight<0:raise ValueError('integration weight')
    def choose(remaining,observed,new_integrations):
        passed={(w,p) for w,p,s in observed if s=='PASS'};remaining=tuple(remaining)
        costs={c:0. for c in passed}
        for c in remaining:
            n=new_integrations[c[1]]
            if type(n)!=int or n<0 or not math.isfinite(penalties[c]):raise ValueError('cost input')
            costs[c]=1.+integration_weight*n+max(0.,penalties[c])
        result=minimum_bundle(task,support,costs,offset)
        if result:
            selected=[(w,p) for w,p in result[1].items() if (w,p) in remaining]
            if selected:return min(selected,key=lambda c:(costs[c],remaining.index(c)))
        return min(remaining,key=lambda c:(costs[c],remaining.index(c)))
    return choose


def minimum_prefix_bundle(task,support,verdicts,*,observed=(),cached_prefixes=(),offset=0,integration_weight=1.,max_combinations=100000):
    """Offline exact small-table teacher: minimum additional checks plus weighted
    union of missing dynamics prefixes among *already known* PASS policies.
    Not optimal adaptive search: future outcomes and full table are oracle-only.
    Prefixes are scoped to one initial state, dynamics and integration resolution.
    Return UNKNOWN rather than truncate enumeration when the combination cap binds.
    """
    from itertools import product
    if not math.isfinite(integration_weight) or integration_weight<0 or type(max_combinations) is not int or max_combinations<1:raise ValueError('cost contract')
    support=tuple(support);H=task['horizon']-offset
    if not support or len(set(support))!=len(support) or not 0<H or not set(support)<=set(task['worlds']):raise ValueError('support')
    v={(w,tuple(tuple(u) for u in p)):s for (w,p),s in verdicts.items()};observed=set((w,tuple(tuple(u) for u in p)) for w,p in observed);cache=set(tuple(tuple(u) for u in p) for p in cached_prefixes)
    if not observed<=set(v) or any(w not in support or len(p)!=H or s not in ('PASS','FAIL','UNKNOWN') for (w,p),s in v.items()):raise ValueError('teacher table')
    choices=[[p for (q,p),s in v.items() if q==w and s=='PASS'] for w in support];n=math.prod(map(len,choices))
    if n>max_combinations:return dict(status='UNKNOWN_COMBINATION_BUDGET',combinations=n)
    best=None;feasible=0
    for paths in product(*choices):
        valid=True
        for i,w in enumerate(support):
            for j in range(i):
                q=support[j]
                for k in range(H):
                    if task['worlds'][w]['observations'][offset:offset+k]==task['worlds'][q]['observations'][offset:offset+k] and paths[i][k]!=paths[j][k]:valid=False;break
                if not valid:break
            if not valid:break
        if not valid:continue
        feasible+=1;checks=sum((w,p) not in observed for w,p in zip(support,paths));prefixes={p[:k] for p in paths for k in range(1,H+1)}-cache;cost=checks+integration_weight*len(prefixes)
        key=(cost,checks,len(prefixes),paths)
        if best is None or key<best:best=key
    if best is None:return dict(status='NO_DISCOVERABLE_PASS_POLICY_IN_TABLE',combinations=n,feasible=0)
    return dict(status='FINITE_ORACLE_MINIMUM',combinations=n,feasible=feasible,cost=best[0],additional_checks=best[1],missing_unique_prefixes=best[2],paths=dict(zip(support,best[3])),formal_sc=False,training_allowed=False)
