"""Exact declared *integer-grid*, irreversible route decision game.
Two sequential resource occupancy intervals per route. Safe WAIT is a declared
assumption; no continuous vehicle/SC authorization. Observation traces enumerate
contingent realizations; prefix conditioning never reveals the realized world.
"""
from functools import lru_cache
from itertools import combinations


def solve_resource_game(worlds, horizon, *, selected=None, start=0):
    W=tuple(worlds); names=tuple(w['id'] for w in W)
    if not W or len(set(names))!=len(W) or type(horizon)!=int or not 1<=horizon<=24:raise ValueError('roster/horizon')
    if type(start)!=int or not 0<=start<=horizon:raise ValueError('absolute start outside declared grid')
    if isinstance(selected,(str,bytes)):raise ValueError('selected support must be a roster')
    if any(len(w['observations'])!=horizon+1 or not all(isinstance(o,str) for o in w['observations']) for w in W):raise ValueError('observation traces')
    routes=tuple(sorted({a for w in W for a in w['routes']}))
    if 'WAIT' in routes or any(not isinstance(n,str) or not n for n in names+routes):raise ValueError('route/world identity')
    identity={}
    for w in W:
        for a,rs in w['routes'].items():
            if len(rs)!=2 or len({r['resource'] for r in rs})!=2:raise ValueError('two resource route')
            key=tuple(r['resource'] for r in rs)
            if identity.setdefault(a,key)!=key:raise ValueError('inconsistent route resource identity')
            end=0
            for r in rs:
                o,c,d,n=(r[k] for k in ('open','close','offset','duration'))
                if any(type(x)!=int for x in (o,c,d,n)) or not 0<=o<c or d<end or n<=0:raise ValueError('resource interval')
                end=d+n
    ids=tuple(range(len(W))) if selected is None else tuple(names.index(x) for x in selected)
    if not ids or len(set(ids))!=len(ids):raise ValueError('selected support')
    def history(i,t):return tuple(W[i]['observations'][:t+1])
    def groups(B,t):
        g={}
        for i in B:g.setdefault(history(i,t),[]).append(i)
        return tuple(tuple(x) for x in g.values())
    def arrival(i,a,t):
        rs=W[i]['routes'].get(a)
        if rs is None:return None
        finish=t+rs[-1]['offset']+rs[-1]['duration']
        if finish>horizon or any(not r['open']<=t+r['offset'] or t+r['offset']+r['duration']>r['close'] for r in rs):return None
        return finish
    @lru_cache(None)
    def dp(B,t,d):
        opts=[]
        if t>=d:
            for a in routes:
                xs=[arrival(i,a,t) for i in B]
                if all(x is not None for x in xs):opts.append((max(xs),a,()))
        if t<horizon:
            children=[(C,dp(C,t+1,d)) for C in groups(B,t+1)]
            if all(v is not None for C,v in children):opts.append((max(v[0] for C,v in children),'WAIT',tuple((C,v) for C,v in children)))
        return min(opts,key=lambda x:(x[0],x[1])) if opts else None
    # independent exhaustive time-indexed feasibility via common actions and
    # histories; no DP cache/arrival helper reuse.
    def reference(d):
        good=set()
        for t in range(horizon,start-1,-1):
            for B in groups(ids,t):
                for a in routes:
                    if t<d:break
                    valid=True
                    for i in B:
                        rs=W[i]['routes'].get(a,[])
                        valid &= bool(rs) and all(r['open']<=t+r['offset'] and t+r['offset']+r['duration']<=min(r['close'],horizon) for r in rs)
                    if valid:good.add((B,t));break
                if t<horizon and all((C,t+1) in good for C in groups(B,t+1)):good.add((B,t))
        return all((B,start) in good for B in groups(ids,start))
    def replay(i,t,v,d):
        if v[1]!='WAIT':
            z=arrival(i,v[1],t)
            if z is None or t<d:raise ValueError('invalid route witness')
            return z,t
        child=[u for C,u in v[2] if i in C]
        if len(child)!=1:raise ValueError('missing public child')
        return replay(i,t+1,child[0],d)
    grid=[];root=None
    for d in range(start,horizon+1):
        vv=[(B,dp(B,start,d)) for B in groups(ids,start)];ok=all(v is not None for B,v in vv)
        if ok!=reference(d):raise AssertionError('independent finite teacher disagreement')
        witnesses=[(names[i],*replay(i,start,v,d)) for B,v in vv for i in B] if ok else []
        worst=max((x[1] for x in witnesses),default=None)
        if ok and worst!=max(v[0] for B,v in vv):raise AssertionError('replay objective disagreement')
        grid.append(dict(earliest_commit=d,verdict='PASS' if ok else 'FAIL',worst_completion=worst,witnesses=witnesses))
        if d==start:root=vv
    D=max((r['earliest_commit'] for r in grid if r['verdict']=='PASS'),default=None)
    if any(a['verdict']=='FAIL' and b['verdict']=='PASS' for a,b in zip(grid,grid[1:])):raise AssertionError('nested earliest decision constraints')
    # Pair relevance uses each world's full feasible option set, not one chosen path.
    tail={i:{a for a in routes if any(arrival(i,a,t) is not None for t in range(start,horizon+1))} for i in ids}
    pairs=[(names[i],names[j],next((t for t in range(start,horizon+1) if history(i,t)!=history(j,t)),None)) for i,j in combinations(ids,2) if history(i,start)==history(j,start) and tail[i] and tail[j] and not tail[i]&tail[j]]
    # None means not separated within this finite horizon, not infinite in reality.
    T=max((p[2] for p in pairs),default=None) if all(p[2] is not None for p in pairs) else None
    public=[]
    def walk(B,t,v):
        public.append(dict(history=list(history(B[0],t)),action=v[1]))
        if v[1]=='WAIT':
            for C,u in v[2]:walk(C,t+1,u)
    if D is not None:
        for B,v in root:walk(B,start,v)
    return dict(scope='EXACT_DECLARED_TWO_RESOURCE_IRREVERSIBLE_START_GRID',public_policy=public,start=start,root_actions=[dict(support=[names[i] for i in B],action=None if v is None else v[1]) for B,v in root],viability=int(D is not None),deferral_grid=D,earliest_robust_completion=grid[0]['worst_completion'],grid=grid,option_latest_start={names[i]:{a:max((t for t in range(start,horizon+1) if arrival(i,a,t) is not None),default=None) for a in routes} for i in ids},relevant_pairs=pairs,guaranteed_sep_within_grid=T,sep_unresolved_within_grid=any(p[2] is None for p in pairs),general_deferral=None,physical_margin=None,formal_sc=False,training_allowed=False,online_allowed=False)
