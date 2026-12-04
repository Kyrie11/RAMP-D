"""Budgeted ordering over the *declared* public policy class, never its support."""
import math

def compatible_cell_order(worlds,paths,scores,common_prefix):
    worlds=tuple(worlds);paths=tuple(tuple(tuple(u) for u in p) for p in paths);cells=[(w,p) for p in paths for w in worlds]
    if not worlds or not paths or len(cells)!=len(set(cells)) or set(scores)!=set(cells) or any(not math.isfinite(x) for x in scores.values()) or type(common_prefix)!=int or not 0<=common_prefix<=len(paths[0]) or any(len(p)!=len(paths[0]) for p in paths):raise ValueError('public cell roster')
    groups={}
    for p in paths:groups.setdefault(p[:common_prefix],[]).append(p)
    bundles=[]
    for prefix,ps in groups.items():
        bundle=[(w,max(ps,key=lambda p:scores[w,p])) for w in worlds]
        bundles.append((min(scores[c] for c in bundle),bundle))
    # Each early bundle is compatible before the observation. Ranking remains
    # heuristic: no claim that a high scoring bundle is safe or optimal.
    ordered=[];seen=set()
    for _,bundle in sorted(bundles,key=lambda x:-x[0]):
        for c in bundle:
            if c not in seen:ordered.append(c);seen.add(c)
    ordered.extend(sorted((c for c in cells if c not in seen),key=lambda c:-scores[c]))
    return ordered
