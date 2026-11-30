"""Finite temporal task candidate selection and full-support policy checking.
Only declared hypothesis descriptions are inputs. Offline oracle labels are never
online inputs. No continuous-vehicle, Native SC or full-margin authorization.
"""
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as Q
from .task_commitment_game import CommitmentGame


def public_cells(game):
    """All cells reachable by safe staging WAIT, even when task continuation fails."""
    cells=set(game.groups(game.root,game.grid[0])); yield 0,tuple(sorted(cells))
    for k,t in enumerate(game.grid[1:],1):
        cells={C for B in cells for C in game.groups(B,t)};yield k,tuple(sorted(cells))


def continuation_signature(game,selected=None):
    """Compare action sets and optimal worst-case completion on ALL wait cells.
    Missing cells are explicit; no claim for arbitrary physical policy trees/rank.
    """
    S=set(game.root if selected is None else selected)
    if not S or not S<=set(game.root):raise ValueError('support subset')
    @lru_cache(None)
    def completion(B,k):
        t=game.grid[k];ends=[]
        for a in game.actions(B,k):
            if a=='WAIT':
                v=[completion(C,k+1) for C in game.groups(B,game.grid[k+1])]
                if all(x is not None for x in v):ends.append(max(v))
            else:
                ends.append(max(t+game.route(i,t,a).traversal+game.route(i,t,a).tail for i in B))
        return min(ends) if ends else None
    rows=[]
    for k,cells in public_cells(game):
        for B in cells:
            C=tuple(i for i in B if i in S);full=game.actions(B,k);reduced=game.actions(C,k) if C else None
            f=completion(B,k);r=completion(C,k) if C else None
            rows.append(dict(time=str(game.grid[k]),worlds=[game.worlds[i].name for i in B],retained=[game.worlds[i].name for i in C],full_actions=list(full),reduced_actions=None if reduced is None else list(reduced),full_completion=None if f is None else str(f),reduced_completion=None if r is None else str(r),equal=bool(C) and set(full)==set(reduced) and f==r))
    return dict(cells=len(rows),mismatch=sum(not r['equal'] for r in rows),rows=rows,scope='DECLARED_SAFE_WAIT_CELLS_NOT_NATIVE_RANK')


def verified_policy_search(game,order,budget=None):
    """CEGAR-like selection: rank proposes worlds, complete support checks policy.
    Reduced infeasibility implies finite full infeasibility (monotonic support),
    confirmed by exact full solve here. A budget miss is UNKNOWN, never safe.
    """
    order=tuple(order)
    if len(order)!=len(game.root) or set(order)!=set(game.root):raise ValueError('world ranking roster')
    if budget is None:budget=len(order)
    if type(budget) is not int or budget<1:raise ValueError('budget')
    selected={order[0]};iterations=[]
    for iteration in range(budget):
        result=game.solve(tuple(sorted(selected)))
        if not result['viable']:
            full=game.solve()
            if full['viable']:raise AssertionError('support monotonicity violated')
            return dict(status='INFEASIBLE_FINITE',iterations=iterations,selected=sorted(selected),policy=None,formal_sc=False)
        replays={game.worlds[i].name:game.replay(i,result['policies'].get(str(game.observation(i,Q(0))))) for i in game.root}
        fails=[i for i in game.root if not replays[game.worlds[i].name]['accepted']]
        iterations.append(dict(selected=sorted(selected),failed_worlds=fails))
        if not fails:return dict(status='VERIFIED_FINITE_POLICY',iterations=iterations,selected=sorted(selected),policy=result['policies'],replay=replays,formal_sc=False)
        if any(i in selected for i in fails):raise AssertionError('selected policy failed')
        if iteration+1<budget:
            selected.add(next(i for i in order if i in fails))
    return dict(status='UNKNOWN_BUDGET',iterations=iterations,selected=sorted(selected),policy=None,formal_sc=False)


def root_teacher(game):
    """Per-world membership of minimal blocking coalitions, offline finite only."""
    if len(game.groups(game.root,Q(0)))!=1:raise ValueError('one root public cell')
    evidence=game.criticality();actions=(*game.task.allowed_routes,'WAIT')
    target=[[int(any(w.name in coalition for coalition in evidence['minimal_blocking_coalitions'].get(a,[]))) for a in actions] for w in game.worlds]
    return target,evidence
