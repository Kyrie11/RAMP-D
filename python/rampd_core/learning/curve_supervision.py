"""Finite continuous-candidate supervision, not unrestricted SC/deferral.
All cells must be independently replayed before using this aggregator.
"""
from itertools import product
import math

VERDICTS=('PASS','FAIL','UNKNOWN')

def aggregate_prefix_grid(worlds,paths,cells,receipt):
    """Common-control prefix lengths 0..H, additional to information constraint.
    This measures a finite branch-commitment grid, not safe WAIT or general D_defer.
    Complete negative requires a FAIL witness for every admissible policy.
    UNKNOWN is neither false nor a positive margin. Nested sets imply bounds.
    """
    worlds=tuple(worlds);paths=tuple(tuple(tuple(u) for u in p) for p in paths)
    if not worlds or len(set(worlds))!=len(worlds) or not paths or len(set(paths))!=len(paths):raise ValueError('roster')
    H=len(paths[0]);keys={(w,p) for w in worlds for p in paths}
    if not H or type(receipt)!=int or not 0<=receipt<=H or any(len(p)!=H for p in paths) or set(cells)!=keys:raise ValueError('complete candidate table required')
    for c in cells.values():
        if c['verdict'] not in VERDICTS or (c['verdict']=='PASS')!=(c.get('margin') is not None) or c.get('margin') is not None and not math.isfinite(c['margin']):raise ValueError('cell evidence')
    policies=[]
    for ps in product(paths,repeat=len(worlds)):
        if any(p[:receipt]!=ps[0][:receipt] for p in ps):continue
        prefix=H
        for j in range(H):
            if any(p[j]!=ps[0][j] for p in ps):prefix=j;break
        cs=[cells[w,p] for w,p in zip(worlds,ps)];vs=[c['verdict'] for c in cs]
        verdict='PASS' if all(v=='PASS' for v in vs) else 'FAIL' if 'FAIL' in vs else 'UNKNOWN'
        m=min(c['margin'] for c in cs) if verdict=='PASS' else None
        policies.append(dict(paths=dict(zip(worlds,ps)),verdict=verdict,common_prefix=prefix,certified_proxy=m,blocking_worlds=[w for w,v in zip(worlds,vs) if v=='FAIL'],certificate_score_witnesses=[w for w,c in zip(worlds,cs) if verdict=='PASS' and c['margin']==m]))
    grid=[]
    for k in range(H+1):
        pp=[p for p in policies if p['common_prefix']>=max(k,receipt)]
        v='PASS' if any(p['verdict']=='PASS' for p in pp) else 'FAIL' if all(p['verdict']=='FAIL' for p in pp) else 'UNKNOWN'
        grid.append(dict(step=k,verdict=v,policy_count=len(pp),pass_count=sum(p['verdict']=='PASS' for p in pp),unknown_count=sum(p['verdict']=='UNKNOWN' for p in pp)))
    lower=max((g['step'] for g in grid if g['verdict']=='PASS'),default=None)
    # Existence itself unknown: do not label a deferral interval for an infeasible or unknown root.
    upper=max(g['step'] for g in grid if g['verdict']!='FAIL') if lower is not None else None
    return dict(scope='FINITE_COMMON_CONTROL_PREFIX_GRID_NOT_GENERAL_DEFERRAL',grid=grid,lower=lower,upper=upper,root_viability=1 if grid[0]['verdict']=='PASS' else 0 if grid[0]['verdict']=='FAIL' else None,policies=policies)
