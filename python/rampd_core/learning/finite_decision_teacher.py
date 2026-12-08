"""Restricted finite safe-wait branch-decision teacher.
Do NOT reinterpret the historical known-branch latest start as dynamic D_defer.
All integer ticks; no Native proof, no continuous or unrestricted general label.
"""
from functools import lru_cache
from itertools import combinations
from ..finite_commitment_reference import commitment_reference


def decision_teacher(worlds,*,horizon=12,common_travel=None):
    W=tuple(worlds);old=commitment_reference(W,horizon=horizon,common_travel=common_travel)
    def obs(i,t):
        w=W[i];return 'SILENCE' if w.receipt is None or w.receipt>t else w.route
    def groups(B,t):
        z={}
        for i in B:z.setdefault(tuple(obs(i,k) for k in range(t+1)),[]).append(i)
        return tuple(tuple(v) for v in z.values())
    root=tuple(range(len(W)))
    def legal(B,t,a):return all(W[i].route==a and t+W[i].travel<=min(W[i].close,horizon) for i in B)
    @lru_cache(None)
    def solve(B,t,d):
        # Branch-specific decisions only. The prefix is the same safe WAIT
        # action until each public branch can legally commit, at time >= d.
        if t>=d:
            for a in ('A','B'):
                if legal(B,t,a):return dict(t=t,action=a)
        if t==horizon:return None
        child={str(C):solve(C,t+1,d) for C in groups(B,t+1)}
        if any(x is None for x in child.values()):return None
        return dict(t=t,action='WAIT',children=child)
    def independent(d):
        # Separate backward dynamic program over all information cells at each tick.
        table={}
        for t in range(horizon,-1,-1):
            for B in groups(root,t):
                route_set=set.intersection(*[{W[i].route} if t+W[i].travel<=min(W[i].close,horizon) else set() for i in B])
                table[t,B]=bool(t>=d and route_set) or (t<horizon and all(table[t+1,C] for C in groups(B,t+1)))
        return all(table[0,B] for B in groups(root,0))
    def replay(i,p,d):
        t=0;B=next(C for C in groups(root,0) if i in C)
        while p is not None and p['t']==t:
            a=p['action']
            if a!='WAIT':return t>=d and legal((i,),t,a)
            t+=1
            if t>horizon:return False
            B=next(C for C in groups(B,t) if i in C);p=p['children'].get(str(B))
        return False
    rows=[];witness=None;D=None
    for d in range(horizon+1):
        ps={str(B):solve(B,0,d) for B in groups(root,0)};ok=all(p is not None for p in ps.values())
        if ok!=independent(d):raise ValueError('independent dynamic decision mismatch')
        if ok:
            if not all(replay(i,ps[str(next(B for B in groups(root,0) if i in B))],d) for i in root):raise ValueError('policy witness replay')
            D=d;witness=ps
        rows.append(dict(not_before_tick=d,dynamically_controllable=ok))
    if any(not a['dynamically_controllable'] and b['dynamically_controllable'] for a,b in zip(rows,rows[1:])):raise ValueError('not-before feasibility must be nested')
    T=old['T_sep_ticks'];unbounded=old['T_sep_unbounded'];
    return dict(scope='EXACT_DISCRETE_SAFE_WAIT_DESIGNATED_BRANCH_DC_ONLY',worlds=old['worlds'],horizon=horizon,common_travel=common_travel,known_branch_latest_start_ticks=old['D_defer_ticks'],restricted_dynamic_deferral_ticks=D,restricted_dynamic_deferral_interval_ticks=None if D is None else [D,D],separation_ticks=T,separation_unbounded=unbounded,restricted_ICG_ticks=None if D is None or T is None else T-D,restricted_ICG_positive=None if D is None else (unbounded or T>D),branch_policy_feasible=D is not None,full_finite_viable=old['finite_viable'],decision_grid=rows,latest_witness=witness,general_deferral=None,physical_margin=None,training_allowed=False,formal_sc=False)
