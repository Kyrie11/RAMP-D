#!/usr/bin/env python3
"""Restricted rolling exact planning and evidence smoke; no real-world authorization."""
import argparse,json,sys,statistics,hashlib
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.finite_receding_planner import optimize_cell,roll_public_game,replay_from
from rampd_core.task_commitment_game import CommitmentGame,Task
from run_task_policy_pilot import make_game
from rampd_core.datasets.split_manifest import canonical_digest

def run(a):
    a.output.mkdir(parents=True,exist_ok=False);rows=[];cells={};roots=[];cost_checks=[]
    def record(seed,g,B,k,objective):
        key=(seed,B,k)
        if key in cells:return
        crit=g.criticality(B,k);acts=g.actions(B,k);wait=[];C=(B,)
        for j in range(k,len(g.grid)):
            if all(g.actions(D,j) for D in C):wait.append(g.grid[j])
            if j+1<len(g.grid):C=tuple(E for D in C for E in g.groups(D,g.grid[j+1]))
        target=dict(task_viability=int(bool(acts)),minimax_arrival=objective,latest_forced_wait_grid_point=str(max(wait)) if wait else None,general_deferral=None,physical_margin=None,critical_roles=crit)
        data=dict(schema='rampd.rolling_public_cell.v1',family=str(seed),split='training' if seed<71000+int(a.tasks*.75) else 'validation',support=list(B),time=str(g.grid[k]),observation=list(g.observation(B[0],g.grid[k])),source=dict(worlds=[dict(name=w.name,receipt=None if w.receipt is None else str(w.receipt),message=w.message,routes=[{k:str(v) for k,v in vars(t).items()} for t in w.routes]) for w in g.worlds],task=dict(goal=g.task.goal,deadline=str(g.task.deadline),allowed_routes=g.task.allowed_routes)),targets=target,formal_sc=False,training_allowed=False,online_allowed=False)
        data['digest']=canonical_digest(data);cells[key]=data
    for seed in range(71000,71000+a.tasks):
        g=make_game(seed);full=g.solve();ref=g.independent_refined_grid();assert ref['viable']==full['viable']
        rootcells=g.groups(g.root,Q(0));opts=[]
        for B in rootcells:
            z=optimize_cell(g,B,0,proposals=B);opts.append(z);assert (z['status']=='OPTIMAL_FINITE_CLASS')==bool(g.actions(B,0));record(seed,g,B,0,z['objective'])
            # Independent feasibility-at-deadline reference, rather than the
            # same minimax DP run on full support. Finite attainable arrivals.
            candidates=sorted({t+r.traversal+r.tail for t in g.grid for i in B for r in g.worlds[i].routes if t+r.traversal+r.tail<=g.task.deadline and r.name in g.task.allowed_routes})
            ref_min=None
            for deadline in candidates:
                test=CommitmentGame(g.worlds,Task(g.task.goal,deadline,g.task.allowed_routes))
                if test.solve(B)['viable']:ref_min=deadline;break
            assert (None if z['objective'] is None else Q(z['objective']))==ref_min
            old=g.policy(B,0);arr=[replay_from(g,i,old,0) for i in B];oldcost=max(arr) if old is not None and all(x is not None for x in arr) else None
            cost_checks.append(dict(seed=seed,reference=None if ref_min is None else str(ref_min),first_feasible=None if oldcost is None else str(oldcost),improved=oldcost is not None and ref_min is not None and ref_min<oldcost))
            for order in ((),B[:1],B[-1:],B):
                r=optimize_cell(g,B,0,proposals=order);assert (r['status'],r['objective'])==(z['status'],z['objective']);roots.append(dict(seed=seed,order=list(order),**r))
        if not full['viable']:continue
        for i in g.root:
            # Zero prior on some physically allowed worlds is an intentional fault.
            weights={j:Q(int(j==g.root[0])) for j in g.root}
            r=roll_public_game(g,i,proposal_order=(g.root[-1],),weights=weights);assert r['status']=='COMPLETED_DECLARED_TASK' and Q(r['arrival'])<=g.task.deadline
            rows.append(dict(seed=seed,simulated_world=i,**r))
            for s in r['steps']:record(seed,g,tuple(s['support']),s['k'],s['planner']['objective'])
    def write(name,rr):
        p=a.output/name;p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rr));return hashlib.sha256(p.read_bytes()).hexdigest()
    hashes={k:write(k,v) for k,v in [('episodes.jsonl',rows),('root_comparisons.jsonl',roots),('cell_evidence.jsonl',list(cells.values())),('objective_reference.jsonl',cost_checks)]}
    out=dict(scope='DECLARED_SAFE_WAIT_ROLLING_FINITE_ONLY',tasks=a.tasks,root_comparisons=len(roots),objective_reference_checks=len(cost_checks),improved_over_first_feasible=sum(r['improved'] for r in cost_checks),episodes=len(rows),viable_tasks=len({r['seed'] for r in rows}),cycles=sum(len(r['steps']) for r in rows),unique_cells=len(cells),positive_cells=sum(r['targets']['task_viability']==1 for r in cells.values()),negative_cells=sum(r['targets']['task_viability']==0 for r in cells.values()),zero_prior_cycles=sum(s['posterior'] is None for r in rows for s in r['steps']),general_deferral_labels=0,physical_margin_labels=0,hashes=hashes,formal_sc=False,training_allowed=False,online_allowed=False)
    (a.output/'summary.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tasks',type=int,default=60);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
