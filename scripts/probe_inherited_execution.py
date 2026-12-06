#!/usr/bin/env python3
"""Same declared numeric plant and four public worlds: eager vs legal reuse."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import ResourceExecution
from rampd_core.curved_branch_reference import INITIAL
from probe_multistage_velocity_planner import task_and_bank
from replay_curved_execution import plant


def run():
    t,bank=task_and_bank();rows=[]
    for truth in t['worlds']:
        for prefer in (False,True):
            eng=ResourceExecution(t,INITIAL,[sum(v)/2 for v in INITIAL]);x=eng.point;trace=[]
            while eng.offset<t['horizon']:
                k=eng.offset;r=eng.plan([p[k:] for p in bank],prefer_inherited=prefer,first=True)
                if not r['completion_certified']:raise ValueError('declared episode did not obtain completion strategy')
                x,_=plant(x,r['control'],(0.,0.),r['certificate'],public_samples={});post=eng.observe(k+1,x,t['worlds'][truth]['observations'][k]);trace.append(dict(offset=k,status=r['status'],new_certificate=r['new_certificate'],checks=r['checks'],integrations=r['integrations'],manager_seconds=r['execution_manager_elapsed_s'],endpoint=x,task_completed=post['task_completed']))
            rows.append(dict(world=truth,prefer_inherited=prefer,trace=trace,completed=trace[-1]['task_completed']))
    summary={}
    for prefer in (False,True):
        eps=[r for r in rows if r['prefer_inherited']==prefer];q=[x for r in eps for x in r['trace']];tail=[x for x in q if x['offset']>0];summary['reuse' if prefer else 'eager']=dict(completed=sum(r['completed'] for r in eps),cycles=len(q),tail_checks=sum(x['checks'] for x in tail),tail_integrations=sum(x['integrations'] for x in tail),tail_manager_seconds=sum(x['manager_seconds'] for x in tail),max_tail_manager_seconds=max(x['manager_seconds'] for x in tail),inherited=sum(not x['new_certificate'] for x in tail))
    return dict(scope='DECLARED_NUMERIC_UNCHANGED_TASK_ONLY_NOT_REALTIME_OR_CARLA',rows=rows,summary=summary,formal_sc=False,physical_authorization=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run();a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(r['summary'])
