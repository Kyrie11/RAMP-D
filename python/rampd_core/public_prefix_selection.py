"""Exact finite certificate-score selection for a single common-prefix partition.
No general observation tree or global continuous optimality claim."""
from collections import defaultdict
import math

def select_prefix_policy(support, cells, common, epsilon):
    """cells: (world, path tuple, certified lower score, nonnegative cost).
    Equivalent to Cartesian enumeration with key (cost,-margin,paths), after
    computing the maximum certified worst margin. No approximate pruning.
    """
    support=tuple(support)
    if not support or len(set(support))!=len(support) or type(common)!=int or common<0 or not math.isfinite(epsilon) or epsilon<0:raise ValueError('prefix selection contract')
    groups=defaultdict(lambda:defaultdict(list));seen=set()
    for w,p,m,c in cells:
        if w not in support or len(p)<common or (w,p) in seen or not math.isfinite(m) or not math.isfinite(c) or c<0:raise ValueError('prefix cell')
        seen.add((w,p));groups[p[:common]][w].append((p,m,c))
    complete=[g for g in groups.values() if all(w in g for w in support)]
    stats=dict(cells=len(seen),prefix_groups=len(groups),complete_groups=len(complete),cartesian_upper=sum(math.prod(len(g[w]) for w in support) for g in complete))
    if not complete:return None,stats
    best=max(min(max(m for p,m,c in g[w]) for w in support) for g in complete);threshold=best-epsilon;out=[]
    for g in complete:
        q={w:[z for z in g[w] if z[1]>=threshold] for w in support}
        if any(not v for v in q.values()):continue
        cost=max(min(c for p,m,c in q[w]) for w in support)
        q={w:[z for z in q[w] if z[2]<=cost] for w in support}
        margin=min(max(m for p,m,c in q[w]) for w in support)
        paths=tuple(min(p for p,m,c in q[w] if m>=margin) for w in support)
        out.append((margin,cost,paths))
    m,c,ps=min(out,key=lambda x:(x[1],-x[0],x[2]));return dict(margin=m,cost=c,paths=ps,best_certified_margin=best),stats
