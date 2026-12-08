#!/usr/bin/env python3
"""Regenerate the existing 240-family safe-staging game roster independently
of model weights. Exact finite route class only; never physical or general SC.
Compare all cells with an independent refined-grid backward DP.
"""
import argparse,json,sys,os,tempfile,shutil
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from run_task_policy_pilot import make_game,features
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha


def independent(g):
    grid=sorted(set(g.grid)|{(a+b)/2 for a,b in zip(g.grid,g.grid[1:])});table={}
    # Public observations are received messages (including absence); no hidden
    # state choice. Compute the route feasibility independently of g.route.
    def cells(t,B):
        groups={}
        for i in B:
            w=g.worlds[i];o=('SILENCE',) if w.receipt is None or t<w.receipt else ('MESSAGE',str(w.receipt),w.message)
            groups.setdefault(o,[]).append(i)
        return [tuple(v) for v in groups.values()]
    for k in reversed(range(len(grid))):
        t=grid[k]
        for B in cells(t,g.root):
            routes={a for a in g.task.allowed_routes if all(any(r.name==a and r.open<=t<=min(r.close-r.traversal,g.task.deadline-r.traversal-r.tail) for r in g.worlds[i].routes) for i in B)}
            wait=k+1<len(grid) and all(table[grid[k+1],C] for C in cells(grid[k+1],B))
            table[t,B]=routes|({'WAIT'} if wait else set())
    return grid,table,cells


def family_rows(seed,split):
    g=make_game(seed);grid,ref,cells=independent(g);source=dict(task=dict(goal=g.task.goal,deadline=str(g.task.deadline),allowed_routes=list(g.task.allowed_routes)),worlds=[dict(id=w.name,receipt=None if w.receipt is None else str(w.receipt),message=w.message,routes=[dict(name=r.name,resource=r.resource,open=str(r.open),close=str(r.close),traversal=str(r.traversal),tail=str(r.tail)) for r in w.routes]) for w in g.worlds]);sd=canonical_digest(source);rows=[]
    for k,t in enumerate(g.grid):
        for B in g.groups(g.root,t):
            acts=set(g.actions(B,k));refacts=ref[t,B];route_actions=acts-{'WAIT'}
            # WAIT on refined grid can end earlier than the coarse next event;
            # viability must agree; compare coarse WAIT at the actual next event.
            wait_ref=k+1<len(g.grid) and all(ref[g.grid[k+1],C] for C in cells(g.grid[k+1],B))
            if bool(acts)!=bool(refacts) or route_actions!=refacts-{'WAIT'} or ('WAIT' in acts)!=wait_ref:raise ValueError('independent finite cell mismatch')
            candidates=[u for j,u in enumerate(g.grid) if j>=k and all(g.actions(C,j) for C in g.groups(B,u))]
            # Complete refined-grid dynamic viability; no point after the last
            # feasible event-grid anchor may remain feasible in this class.
            possible=[u for u in grid if u>=t and all(ref[u,C] for C in cells(u,B))]
            d=max(candidates,default=None)
            if d!=max(possible,default=None):raise ValueError('finite forced-wait bound mismatch')
            # Closed feasible start interval for a COMMON irreversible route,
            # conditional on current support; not an arbitrary continuous policy.
            options={}
            for a in g.task.allowed_routes:
                rr=[next((r for r in g.worlds[i].routes if r.name==a),None) for i in B]
                if all(r is not None for r in rr):
                    lo=max([t]+[r.open for r in rr]);hi=min(min(r.close-r.traversal,g.task.deadline-r.traversal-r.tail) for r in rr)
                    options[a]=[str(lo),str(hi)] if lo<=hi else None
                else:options[a]=None
            z=dict(schema='rampd.finite_safe_wait_task_views.v1',family=seed,split=split,source_digest=sd,anchor_s=str(t),support=[g.worlds[i].name for i in B],public_history=list(g.observation(B[0],t)),targets=dict(viability=int(bool(acts)),feasible_actions=sorted(acts),latest_forced_wait_absolute_s=None if d is None else str(d),remaining_forced_wait_s=None if d is None else str(d-t),common_option_start_intervals_s=options,physical_margin=None,general_deferral=None),scope='COMPLETE_DECLARED_SAFE_STAGING_ROUTE_CLASS',training_allowed=False,online_allowed=False,formal_sc=False);z['digest']=canonical_digest(z);rows.append(z)
    root=g.solve()
    if not all(bool(r['targets']['viability']) for r in rows if r['anchor_s']=='0')==root['viable']:raise ValueError('root policy replay')
    return dict(family=seed,split=split,source=source,source_digest=sd,root_viable=root['viable'],root_policy=root['policies'],root_replay=root['replay'],formal_sc=False,training_allowed=False),rows


def run(out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));counts=Counter()
    try:
        with (tmp/'families.jsonl').open('x') as f,(tmp/'cells.jsonl').open('x') as c:
            for i in range(240):
                s='training' if i<180 else 'validation';family,rows=family_rows(34000+i,s);f.write(json.dumps(family,allow_nan=False)+'\n');counts[s+':families']+=1;counts[s+':root_positive']+=family['root_viable']
                for r in rows:
                    t=r['targets'];counts[s+':cells']+=1;counts[s+':positive']+=t['viability'];counts[s+':forced_wait_known']+=t['remaining_forced_wait_s'] is not None;counts[s+':common_option_intervals']+=sum(x is not None for x in t['common_option_start_intervals_s'].values());c.write(json.dumps(r,allow_nan=False)+'\n')
        z=dict(scope='FULL_EXISTING_DECLARED_SAFE_WAIT_ROSTER_NOT_CONTINUOUS_SC',family_range=[34000,34239],counts=dict(counts),files={n:file_sha(tmp/n) for n in ('families.jsonl','cells.jsonl')},independent_refined_grid_all_cells=True,general_deferral_labels=0,physical_margin_labels=0,training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(z,indent=2));tmp.rename(out);return z
    except BaseException:
        shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.output))
