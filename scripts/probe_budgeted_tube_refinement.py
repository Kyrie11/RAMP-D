#!/usr/bin/env python3
"""Same three declared geometry tasks, no precomputed optimized proposal input.
The nominal + tube-hint proposal is a bounded diagnostic; final independent
verification covers every declared world. Wall-clock soft budget, not WCET.
"""
import argparse,json,sys,time,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from scipy.optimize import minimize
from rampd_core.curved_branch_reference import INITIAL
from rampd_core.budgeted_refinement import refine_under_budget
from probe_multistage_velocity_planner import task_and_bank
from probe_continuous_public_control import slacks
from probe_tube_control_refinement import propose,probe


def run(source,out,budgets,proposal_min_seconds=2.,verification_reserve_seconds=2.):
    if not budgets or len(set(budgets))!=len(budgets) or any(not math.isfinite(b) or b<0 for b in budgets):raise ValueError('budget roster')
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for row in json.loads((source/'rows.json').read_text()):
        task=row['task'];bank=task_and_bank()[1];support=tuple(task['worlds'])
        if support!=('0','1','2','3') or task['horizon']!=6:raise ValueError('declared family only')
        for seconds in budgets:
            def proposal(deadline,checks,integrations):
                # probe() integrates two 6-control paths and verifies two worlds.
                # No candidate proof is reused across integration resolutions.
                if (checks is not None and checks<2) or (integrations is not None and integrations<12) or time.perf_counter()>=deadline:return dict(paths=[],checks=0,integrations=0)
                nominal=minimize(lambda z:-z[3],[.5,.5,.5,-1.],bounds=[(0.,1.)]*3+[(-10,10)],constraints=[{'type':'ineq','fun':lambda z:[v-z[3] for v in slacks(task,z)]}],method='SLSQP',options={'maxiter':80,'ftol':1e-10})
                if time.perf_counter()>=deadline:return dict(paths=[],checks=0,integrations=0)
                _,_,pad=probe(task,nominal.x,.0078125)
                if time.perf_counter()>=deadline:return dict(paths=[],checks=2,integrations=12)
                z=propose(task,nominal.x,pad).x
                from probe_continuous_public_control import path
                return dict(paths=[path(z[0],z[1],True),path(z[0],z[2],False)],checks=2,integrations=12)
            r=refine_under_budget(task,INITIAL,support,0,bank,seconds=seconds,proposer=proposal,proposal_min_seconds=proposal_min_seconds,verification_reserve_seconds=verification_reserve_seconds)
            rows.append(dict(family=row['family'],budget_s=seconds,**{k:v for k,v in r.items() if k not in ('budget_s','result','policy')},policy=r['policy']));(out/'partial_rows.json').write_text(json.dumps(rows,allow_nan=False));print(row['family'],seconds,r['status'],r['elapsed_s'],flush=True)
    (out/'rows.json').write_text(json.dumps(rows,allow_nan=False));(out/'summary.json').write_text(json.dumps(dict(scope='DECLARED_BUDGETED_REFINEMENT_NOT_REALTIME_OR_GENERAL_SC',budgets={str(b):dict(tasks=sum(r['budget_s']==b for r in rows),certified=sum(r['budget_s']==b and r['completion_certified'] for r in rows),overruns=sum(r['budget_s']==b and r['soft_budget_overrun'] for r in rows),mean_seconds=sum(r['elapsed_s'] for r in rows if r['budget_s']==b)/sum(r['budget_s']==b for r in rows)) for b in budgets},formal_sc=False,physical_authorization=False,training_allowed=False),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--budgets',type=float,nargs='+',default=[1.,5.,20.]);p.add_argument('--proposal-min-seconds',type=float,default=2.);p.add_argument('--verification-reserve-seconds',type=float,default=2.);a=p.parse_args();run(a.source,a.output,a.budgets,a.proposal_min_seconds,a.verification_reserve_seconds)
