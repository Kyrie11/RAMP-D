"""Finite certificate discovery utility, not feasibility of a physical task."""
from collections import defaultdict
import math


def adaptive_bundle_cell(remaining,passed,scores,support,common):
    """Choose an untested cell that helps complete a public prefix. Known PASS
    already resolves that world/prefix; checked non-PASS has no new certificate.
    No unsupported world or candidate removed from the verifier roster.
    Scores are heuristic, not independent probability products.
    """
    remaining=tuple(remaining);support=tuple(support)
    if not remaining or len(set(remaining))!=len(remaining) or len(set(support))!=len(support) or not support or any(w not in support or len(p)<common for w,p in remaining) or any(c not in scores or not math.isfinite(scores[c]) for c in remaining):raise ValueError('search value inputs')
    groups=defaultdict(lambda:defaultdict(list))
    for c in remaining:groups[c[1][:common]][c[0]].append(c)
    known={(w,p[:common]) for w,p in passed};candidates=[]
    for prefix,g in groups.items():
        missing=[w for w in support if (w,prefix) not in known]
        if not missing or any(w not in g for w in missing):continue
        best=[max(g[w],key=lambda c:scores[c]) for w in missing]
        # Complete one promising bundle rather than consume budget in mutually
        # incompatible groups. Finite fixed certificate discovery only.
        candidates.append((len(missing),-min(scores[c] for c in best),best))
    if candidates:
        _,_,best=min(candidates,key=lambda z:(z[0],z[1]));return max(best,key=lambda c:scores[c])
    return remaining[0]
