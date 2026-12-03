"""Finite public-policy CEGAR harness, independent of learned proposal support.
Only the separately supplied exact CommitmentGame defines the allowed support.
Prediction IDs/scores influence search order; no returned result authorizes
continuous motion. This is a planner-facing seam, not a general SC verifier.
"""
from fractions import Fraction as Q
import math
from copy import deepcopy


def search_public_game(game, proposals=(), *, priority=None, expand=None, max_replays=None):
    """proposals: declared mappings to existing independent world IDs, NOT
    automatic nearest trajectory matches. expand receives a verified rejected
    world ID, but cannot alter the game or support. max_replays counts *explicit*
    independent replay calls only, not exact subset synthesis internals.
    """
    root=tuple(game.root); support=tuple(game.worlds[i].name for i in root)
    if not root or len(set(support))!=len(root):raise ValueError('support identity')
    snapshot=(game.worlds,game.task,game.grid,game.root)
    def check_support():
        if (game.worlds,game.task,game.grid,game.root)!=snapshot:raise ValueError("independent support changed")
    ids=dict(zip(support,root));order=list(proposals)
    if len(set(order))!=len(order) or not set(order)<=set(ids):raise ValueError('proposal mapping')
    if max_replays is not None and (type(max_replays) is not int or max_replays<0):raise ValueError('replay budget')
    selected={ids[order[0]] if order else root[0]};trace=[];n=0
    def result(status,policy=None,replay=None):
        return dict(status=status,policy=policy,replay=replay,full_support=list(support),selected=[game.worlds[i].name for i in sorted(selected)],explicit_replays=n,iterations=trace,formal_sc=False,scope='EXACT_DECLARED_SAFE_WAIT_PUBLIC_GAME_NOT_CONTINUOUS_SC')
    for _ in root:
        sub=game.solve(tuple(sorted(selected)))
        if not sub['viable']:
            # Exact finite class and unchanged full event grid are essential.
            # Independently check full solve, not a failed heuristic search.
            if game.solve()['viable']:raise AssertionError('support monotonicity')
            return result('INFEASIBLE_FINITE')
        p=sub['policies'];row=dict(selected=[game.worlds[i].name for i in sorted(selected)],checks=[]);trace.append(row)
        scores={} if priority is None else priority(deepcopy(p),tuple(row['selected']))
        check_support()
        if not isinstance(scores,dict) or not set(scores)<=set(ids) or any(type(v) not in (float,int) or not math.isfinite(v) for v in scores.values()):raise ValueError('priority scores')
        # Every allowed support atom remains present, even when absent/zero in proposal.
        ordered=sorted(root,key=lambda i:(-scores.get(game.worlds[i].name,0.),order.index(game.worlds[i].name) if game.worlds[i].name in order else len(order),i))
        checks={};failed=None
        for i in ordered:
            if max_replays is not None and n>=max_replays:return result('UNKNOWN_BUDGET')
            name=game.worlds[i].name;r=game.replay(i,p.get(str(game.observation(i,Q(0)))));n+=1;checks[name]=r;row['checks'].append(dict(world=name,accepted=r['accepted'],reason=r.get('reason')))
            if not r['accepted']:
                if i in selected:raise AssertionError('selected policy failed replay')
                failed=i;break
        if failed is None:
            if set(checks)!=set(support):raise AssertionError('incomplete replay')
            return result('VERIFIED_FINITE_POLICY',p,checks)
        name=game.worlds[failed].name;row['counterexample']=name
        if expand is not None:
            # Expansion is advisory and only receives the verified counterexample.
            # The independent roster is immutable for this search invocation.
            row['expansion_requested']=name;expand(name)
            check_support()
        selected.add(failed)
    raise AssertionError('finite search exhausted')
