#!/usr/bin/env python3
"""Replay the same prior tasks using a common refinement budget. No training or
continuous-optimality claim. Generated proposals are archived, not optimized here."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import search_with_refinement,verify_candidate
from rampd_core.curved_branch_reference import INITIAL
from probe_multistage_velocity_planner import task_and_bank

def run(source,out,seconds,checks):
    rows=[];bank=task_and_bank()[1]
    for f in json.loads((source/'rows.json').read_text()):
        t=f['task'];paths=bank+[tuple(tuple(u) for u in z['path']) for z in f['policy'].values()];sup=tuple(t['worlds']);r=search_with_refinement(t,INITIAL,sup,0,paths,soft_seconds=seconds,max_checks=checks)
        if r['policy']:
            for w,z in r['policy'].items():assert verify_candidate(t,INITIAL,z['path'],z['certificates'],w)['status']=='PASS'
        rows.append(dict(family=f['family'],status=r['status'],checks=r['checks'],integrations=r['integrations'],elapsed_s=r['elapsed_s'],stages=r['refinement_stages'],soft_budget_overrun=r['soft_budget_overrun'],world_replays=len(r['policy'] or {})))
    result=dict(scope='ARCHIVED_PROPOSALS_SHARED_SOFT_BUDGET_NOT_HARD_REALTIME',seconds=seconds,checks=checks,rows=rows,certified=sum(r['status'].startswith('CERTIFIED') for r in rows),physical_authorization=False);out.write_text(json.dumps(result,indent=2,allow_nan=False));print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=25.);p.add_argument('--checks',type=int,default=100);a=p.parse_args();run(a.source,a.output,a.seconds,a.checks)
