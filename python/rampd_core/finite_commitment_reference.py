"""Exact finite irreversible route-choice game; not Native physical certification.
The only common prefix is WAIT at a declared safe staging cell. World support
contains legal route choices, entry/exit deadlines and observation schedules.
The actual realized world is never an input. All times are integer ticks.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

@dataclass(frozen=True)
class BranchWorld:
    name:str
    route:str
    close:int
    travel:int
    receipt:int|None
    def __post_init__(self):
        if not self.name or self.route not in ('A','B') or any(type(x) is not int or x<1 for x in (self.close,self.travel)) or (self.receipt is not None and (type(self.receipt) is not int or self.receipt<0)):raise ValueError('world')


def commitment_reference(worlds,*,horizon=12,common_travel=None):
    """Fixed WAIT prefix, branch choice irreversible, traversal continuously declared legal
    until close; one tick decision grid. Distinguishable branches mean distinct routes.
    D is latest branch-decision time IF route class known, not actual realized receipt.
    The finite game additionally checks common alternatives. No physical margin label.
    """
    W=tuple(worlds)
    if not 2<=len(W)<=8 or len({w.name for w in W})!=len(W) or {w.route for w in W}!={'A','B'} or type(horizon) is not int or not 1<=horizon<=100 or (common_travel is not None and (type(common_travel) is not int or common_travel<1)):raise ValueError('finite commitment context')
    def obs(w,t):return 'SILENCE' if w.receipt is None or w.receipt>t else w.route
    def partition(B,t):
        groups={}
        for i in B:groups.setdefault(obs(W[i],t),[]).append(i)
        return tuple(tuple(v) for v in groups.values())
    def legal(w,t,route):return route==w.route and t+w.travel<=min(w.close,horizon)
    # Check known-branch continuation by enumerating each possible decision time.
    latest={w.name:max((t for t in range(horizon+1) if legal(w,t,w.route)),default=None) for w in W}
    D=min(latest.values()) if all(v is not None for v in latest.values()) else None
    D_check=max((t for t in range(horizon+1) if all(legal(w,t,w.route) for w in W)),default=None)
    if D!=D_check:raise ValueError('deadline disagreement')
    # Full prefix observation histories, not max receipt; silence can be informative
    # only under the explicitly enumerated complete hypothesis set.
    cap=max([w.receipt for w in W if w.receipt is not None]+[0]);separations=[]
    for a,b in combinations(W,2):
        if a.route==b.route:continue
        t=next((i for i in range(cap+1) if obs(a,i)!=obs(b,i)),None)
        separations.append(dict(worlds=[a.name,b.name],separation_tick=t))
    T=max(x['separation_tick'] for x in separations) if all(x['separation_tick'] is not None for x in separations) else None
    # Independent observation prefix partition check.
    T_check=next((t for t in range(cap+1) if all(len({W[i].route for i in B})==1 for B in _prefix_groups(W,t,obs))),None)
    if T!=T_check:raise ValueError('separation disagreement')
    @lru_cache(None)
    def viable(B,t):
        if any(all(legal(W[i],t,r) for i in B) for r in ('A','B')):return True
        if common_travel is not None and t+common_travel<=horizon:return True
        return t<horizon and all(viable(C,t+1) for C in partition(B,t+1))
    root=tuple(range(len(W)));win=all(viable(B,0) for B in partition(root,0))
    # Second check: exhaustive common WAIT stopping times per public route class.
    # In this declared nested-window game, waiting until full separation is
    # sufficient iff T <= D; partial information may allow earlier commitments,
    # so cross-check by a backwards table rather than assume equivalence.
    reachable={0:set(partition(root,0))}
    for t in range(horizon):reachable[t+1]={C for B in reachable[t] for C in partition(B,t+1)}
    table={}
    for t in range(horizon,-1,-1):
        for B in reachable[t]:
            choices=[r for r in ('A','B') if all(legal(W[i],t,r) for i in B)]
            if common_travel is not None and t+common_travel<=horizon:choices.append('COMMON')
            if t<horizon and all(table[t+1,C] for C in partition(B,t+1)):choices.append('WAIT')
            table[t,B]=tuple(choices)
    if win!=all(bool(table[0,B]) for B in reachable[0]):raise ValueError('finite game disagreement')
    return dict(scope='EXACT_DECLARED_FINITE_BRANCH_DECISION_GAME_NOT_NATIVE',worlds=[w.__dict__ for w in W],horizon=horizon,common_travel=common_travel,latest_branch_decision_ticks=latest,D_defer_ticks=D,T_sep_ticks=T,T_sep_unbounded=T is None,ICG_ticks=None if D is None or T is None else T-D,ICG_positive=None if D is None else T is None or T>D,pair_separation=separations,finite_viable=win,root_actions=[list(table[0,B]) for B in reachable[0]],belief_time_cells=sum(map(len,reachable.values())),physical_margin=None,formal_sc=False,training_allowed=False)


def _prefix_groups(W,t,obs):
    groups={}
    for i,w in enumerate(W):groups.setdefault(tuple(obs(w,k) for k in range(t+1)),[]).append(i)
    return tuple(groups.values())
