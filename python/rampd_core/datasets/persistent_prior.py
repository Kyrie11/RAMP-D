"""Positive factorized proposal from partially identified persistent delays.
Caller declares finite per-actor parameter ranges, not empirical hard support.
No assertion of real-world independence or exhaustive physical support.
"""
from collections import Counter
import math

def fit_factorized(runs, supports, *, pseudocount=1., iterations=40):
    from .joint_response_reference import IDS
    if set(supports)!=set(IDS[1:]) or not math.isfinite(pseudocount) or pseudocount<=0 or type(iterations) is not int or iterations<1:raise ValueError('declared delay support')
    supports={i:tuple(sorted(set(v))) for i,v in supports.items()}
    if any(not s or any(type(v) is not int or not 0<=v<10 for v in s) for s in supports.values()):raise ValueError('supported age range')
    runs=list(runs)
    if not runs or any(r['family']>=6 for r in runs):raise ValueError('training family only')
    # Family-balanced evidence, one persistent configuration per run. Age is
    # clipped at 10 in this simulator, so delay support must be below 10.
    if len({r['digest'] for r in runs})!=len(runs):raise ValueError('duplicate source run')
    counts=Counter(r['family'] for r in runs);obs={i:[] for i in supports};stats=Counter()
    for r in runs:
        for i,s in supports.items():
            j=IDS.index(i);possible=set(s)
            for f in r['frames']:
                if f['eligible'][j]:
                    age=round(f['features'][j][0]*10);move=bool(f['actions'][i]);possible={d for d in possible if (age>d)==move}
            if not possible:raise ValueError('declared support misses observed response')
            if possible==set(s):stats['uninformative']+=1;continue
            stats['identified' if len(possible)==1 else 'partial']+=1
            obs[i].append((possible,1/counts[r['family']]))
    p={i:{d:1/len(s) for d in s} for i,s in supports.items()}
    for _ in range(iterations):
        for i,s in supports.items():
            c={d:pseudocount for d in s}
            for subset,w in obs[i]:
                z=sum(p[i][d] for d in subset)
                for d in subset:c[d]+=w*p[i][d]/z
            z=sum(c.values());p[i]={d:v/z for d,v in c.items()}
    return dict(probabilities=p,counts=dict(stats),families=len(counts),support_complete=False,formal_sc=False)

def probability(prior,config):
    p=prior['probabilities']
    if set(config)!=set(p) or any(config[i] not in p[i] for i in p):return None
    return math.prod(p[i][config[i]] for i in p)
