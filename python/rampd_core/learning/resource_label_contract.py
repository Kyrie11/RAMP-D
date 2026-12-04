"""Independent deadline-bounded exhaustive oracle for declared grid labels.
No continuous impossibility, physical margin or ICG authorization follows.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations


def independent_grid(worlds,horizon):
    # Group complete histories, with a fresh Boolean backward oracle for every
    # (minimum commitment time, completion cap) pair; no teacher DP reuse.
    groups=[]
    for t in range(horizon+1):
        g=defaultdict(list)
        for w in worlds:g[tuple(w['observations'][:t+1])].append(w)
        groups.append(g)
    def solve(d,cap):
        good=set()
        for t in range(cap,-1,-1):
            for h,W in groups[t].items():
                actions=set.intersection(*(set(w['routes']) for w in W))
                direct=t>=d and any(all(all(r['open']<=t+r['offset'] and t+r['offset']+r['duration']<=min(r['close'],cap) for r in w['routes'][a]) for w in W) for a in actions)
                children=[h1 for h1 in groups[t+1] if h1[:-1]==h] if t<cap else []
                if direct or children and all(c in good for c in children):good.add(h)
        return all(h in good for h in groups[0])
    return [next((cap for cap in range(d,horizon+1) if solve(d,cap)),None) for d in range(horizon+1)]


def option_diagnostics(worlds,horizon):
    """Exact option/start compatibility, not general decision relevance or T_sep."""
    opts={w['id']:{(a,t) for a,rs in w['routes'].items() for t in range(horizon+1) if all(r['open']<=t+r['offset'] and t+r['offset']+r['duration']<=min(r['close'],horizon) for r in rs)} for w in worlds}
    pairs=[]
    for w,v in combinations(worlds,2):
        a,b=opts[w['id']],opts[v['id']]
        if w['observations'][0]!=v['observations'][0] or not a or not b:continue
        same_route=bool({r for r,t in a}&{r for r,t in b});same_start=bool(a&b)
        if not same_start:
            pairs.append(dict(worlds=[w['id'],v['id']],shared_route_id=same_route,shared_route_and_start=False,first_distinct_history=next((t for t in range(horizon+1) if w['observations'][:t+1]!=v['observations'][:t+1]),None)))
    # Multiworld obstruction is not equivalent to pairwise incompatibility.
    return dict(pair_no_common_route_start=pairs,scope='ROOT_ROUTE_START_SET_DIAGNOSTIC_NOT_ICG')
