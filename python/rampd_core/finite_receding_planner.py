"""Exact minimax arrival optimization and rolling public-information execution.
Only the declared safe-WAIT/single irreversible route game is covered. This is
not a vehicle controller, continuous optimizer, or general SC certificate.
Prediction priorities are advisory and never determine the allowed support.
"""
from fractions import Fraction as Q
from functools import lru_cache
from copy import deepcopy
import math
from .task_commitment_game import CommitmentGame


def replay_from(game, i, node, k):
    """Independent arithmetic replay starting at an event-grid state."""
    t=game.grid[k]
    while node is not None:
        if Q(node['time'])!=t:return None
        a=node['action']
        if a!='WAIT':
            r=game.route(i,t,a) if a in game.task.allowed_routes else None
            return None if r is None else t+r.traversal+r.tail
        until=Q(node['until'])
        if until<=t or until not in game.grid:return None
        t=until
        node=node['branches'].get(str(game.observation(i,t)))
    return None


def optimize_cell(game, support, k, *, proposals=(), budget=None, priority=None):
    """CEGAR minimax completion on one public information cell.
    Subset optimum is a lower bound. A policy replayed on every full-support
    atom with matching cost proves optimality in this finite class. A missing
    branch, failed replay, or worse cost triggers expansion. Budget exhaustion
    returns UNKNOWN, not an executable policy.
    """
    if type(game) is not CommitmentGame:raise ValueError('declared game only')
    g=CommitmentGame(deepcopy(game.worlds),deepcopy(game.task))
    if g.grid!=game.grid or g.root!=game.root:raise ValueError('grid identity')
    B=tuple(sorted(support));order=tuple(proposals)
    if not B or len(set(B))!=len(B) or not set(B)<=set(g.root) or type(k) is not int or not 0<=k<len(g.grid) or len(g.groups(B,g.grid[k]))!=1:raise ValueError('public cell')
    if len(set(order))!=len(order) or not set(order)<=set(B) or budget is not None and (type(budget) is not int or budget<0):raise ValueError('proposal/budget')
    @lru_cache(None)
    def dp(C,j):
        t=g.grid[j]; choices=[]
        for a in g.task.allowed_routes:
            routes=[g.route(i,t,a) for i in C]
            if all(r is not None for r in routes):choices.append((max(t+r.traversal+r.tail for r in routes),{'time':str(t),'action':a}))
        if j+1<len(g.grid):
            cells=g.groups(C,g.grid[j+1]);subs=[dp(D,j+1) for D in cells]
            if all(v is not None for v in subs):
                choices.append((max(v[0] for v in subs),{'time':str(t),'action':'WAIT','until':str(g.grid[j+1]),'branches':{str(g.observation(D[0],g.grid[j+1])):v[1] for D,v in zip(cells,subs)}}))
        return min(choices,key=lambda z:z[0]) if choices else None
    selected=set(order or B[:1]);checks=0;trace=[]
    def result(status,**kw):return dict(status=status,full_support=list(B),selected=sorted(selected),replays=checks,trace=trace,scope='EXACT_FINITE_PUBLIC_CELL_MINIMAX_ARRIVAL',formal_sc=False,online_allowed=False,**kw)
    for _ in B:
        v=dp(tuple(sorted(selected)),k)
        if v is None:return result('INFEASIBLE_FINITE_CLASS',policy=None,objective=None)
        lower,policy=v;bad=None;arrivals={}
        scores={} if priority is None else priority(deepcopy(policy),tuple(sorted(selected)),lower,B,k)
        if not isinstance(scores,dict) or not set(scores)<=set(B) or any(type(v) not in (int,float) or not math.isfinite(v) for v in scores.values()):raise ValueError('priority roster')
        base_order=tuple(order)+tuple(i for i in B if i not in order)
        for i in sorted(base_order,key=lambda i:-scores.get(i,0.)):
            if budget is not None and checks>=budget:return result('UNKNOWN_BUDGET',policy=None,objective=None)
            a=replay_from(g,i,policy,k);checks+=1;arrivals[i]=None if a is None else str(a)
            if a is None or a>lower:
                if i in selected:raise AssertionError('subset objective mismatch')
                bad=i;break
        trace.append(dict(lower=str(lower),arrivals=arrivals,counterexample=bad,selected=sorted(selected),policy=deepcopy(policy)))
        if bad is None:
            if set(arrivals)!=set(B) or max(map(Q,arrivals.values()))!=lower:raise AssertionError('objective binding')
            return result('OPTIMAL_FINITE_CLASS',policy=deepcopy(policy),objective=str(lower))
        selected.add(bad)
    raise AssertionError('finite expansion exhausted')


def roll_public_game(game, actual_world, *, proposal_order=(), weights=None, priority=None):
    """Restricted numerical/event execution harness. The simulator alone reads
    actual_world. At each WAIT endpoint, public observations filter hard support;
    zero statistical weights cannot delete a compatible atom. No actuator.
    """
    if actual_world not in game.root:raise ValueError('simulation world')
    if weights is None:weights={i:Q(1,len(game.root)) for i in game.root}
    if set(weights)!=set(game.root) or any(v<0 for v in weights.values()) or sum(weights.values())!=1:raise ValueError('statistical prior')
    B=game.root;steps=[];k=0
    while True:
        obs=game.observation(actual_world,game.grid[k]);B=tuple(i for i in B if game.observation(i,game.grid[k])==obs)
        if not B:return dict(status='UNKNOWN_OBSERVATION_OUTSIDE_SUPPORT',steps=steps)
        norm=sum(weights[i] for i in B);posterior={str(i):str(weights[i]/norm) for i in B} if norm else None
        # Inputs to planner: public belief and clock only, never actual_world.
        p=optimize_cell(game,B,k,proposals=tuple(i for i in proposal_order if i in B),priority=priority);steps.append(dict(k=k,time=str(game.grid[k]),observation=list(obs),support=list(B),posterior=posterior,planner=p))
        if p['status']!='OPTIMAL_FINITE_CLASS':return dict(status=p['status'],steps=steps,arrival=None)
        node=p['policy'];a=node['action']
        if a!='WAIT':
            arrival=replay_from(game,actual_world,node,k)
            if arrival is None:raise AssertionError('certified route execution')
            return dict(status='COMPLETED_DECLARED_TASK',steps=steps,arrival=str(arrival))
        k=game.grid.index(Q(node['until']))
