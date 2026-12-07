#!/usr/bin/env python3
"""Historical straight hard family: staged discovery and committed execution."""
import argparse,json,sys,time,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,digest,generate
from rampd_core.multistage_resource_planner import ResourceExecution,search,verify_candidate,check_public
from probe_multistage_velocity_planner import task_and_bank
from probe_continuous_public_control import path,slacks,state
from probe_tube_control_refinement import propose
from replay_curved_execution import plant
from scipy.optimize import minimize


def root_proposer(task):
    if task['horizon']!=6 or tuple(task['worlds'])!=('0','1','2','3') or task.get('geometry') is not None or any(z['obstacles'] for z in task['worlds'].values()):raise ValueError('historical straight root proposal only')
    def run(deadline,checks,integrations):
        c=i=0
        def ret(paths=(),status='PROPOSAL_ONLY'):return dict(paths=list(paths),checks=c,integrations=i,status=status)
        if (checks is not None and checks<10) or (integrations is not None and integrations<12) or time.perf_counter()>=deadline:return ret(status='SKIPPED_ADMISSION')
        nominal=minimize(lambda z:-z[3],[.5,.5,.5,-1.],bounds=[(0.,1.)]*3+[(-10,10)],constraints=[{'type':'ineq','fun':lambda z:[v-z[3] for v in slacks(task,z)]}],method='SLSQP',options={'maxiter':80,'ftol':1e-10})
        z=nominal.x;pads=[]
        for w,p in zip(('0','2'),(path(z[0],z[1],True),path(z[0],z[2],False))):
            cert=[];prev=INITIAL
            for u in p:
                if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
                i+=1
                try:seg=generate(prev,[u],max_step_s=.0078125)[0]
                except ValueError:return ret(status='PROPOSAL_INTEGRATION_UNKNOWN')
                cert.append(seg);prev=seg['endpoint']
            if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
            c+=1;r=verify_candidate(task,INITIAL,p,cert,w);x,v,_=state(p,6);e=r['endpoint'];pads.append([max(0.,x-e[0][0]),max(0.,e[0][1]-x),max(0.,v-e[3][0]),max(0.,e[3][1]-v)])
        if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
        z=propose(task,z,pads).x
        if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
        return ret([path(z[0],z[1],True),path(z[0],z[2],False)])
    return run


def run(source,out,seconds=30.,max_checks=64):
    out.mkdir(parents=True,exist_ok=False)
    row=next(r for r in json.loads((source/'rows.json').read_text()) if r['family']==0);task=row['task'];bank=task_and_bank()[1];ws=tuple(task['worlds']);pt=[sum(x)/2 for x in INITIAL]
    baseline=search(task,INITIAL,ws,0,bank,first=True,max_step_s=.0078125,stop_when_no_bundle=True,soft_seconds=seconds,max_checks=max_checks)
    base={k:baseline[k] for k in ('status','checks','integrations','elapsed_s','completion_certified','finite_stop_reason')}
    e=ResourceExecution(task,INITIAL,pt,require_commit=True)
    r=e.managed_cycle(bank,soft_seconds=seconds,max_checks=max_checks,staged_refinement=dict(reuse_fine=True,coarse_max_checks=8,proposal_min_seconds=2.,verification_reserve_seconds=2.,proposer=root_proposer(task)))
    result=dict(scope='HISTORICAL_STRAIGHT_HARD_FAMILY_MANAGED_INTEGRATION_NOT_DYNAMIC_REA_OR_PHYSICAL_AUTHORIZATION',baseline=base,managed={k:v for k,v in r.items() if k not in ('certificate','policy')},task_digest=digest(task),episodes=[],training_allowed=False,formal_sc=False,physical_authorization=False)
    def save():(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    save()
    if r['commit'] is not None:
        check_public(task,ws,{w:z['path'] for w,z in r['policy'].items()},0)
        (out/'root_policy.json').write_text(json.dumps(r['policy'],allow_nan=False))
        for truth in ws:
            eng=copy.deepcopy(e);cur=r;trace=[]
            for k in range(task['horizon']):
                if k:cur=eng.managed_cycle([],soft_seconds=seconds,max_checks=0)
                if not cur['commit']:
                    trace.append(dict(status=cur['status'],checks=cur['checks'],integrations=cur['integrations'],post=None));break
                x,_=plant(eng.point,cur['control'],(0.,0.),cur['certificate']);post=eng.observe(k+1,x,task['worlds'][truth]['observations'][k],commit=cur['commit']);trace.append(dict(status=cur['status'],initial_status=cur['initial_status'],checks=cur['checks'],integrations=cur['integrations'],commit=cur['commit'],post=post))
            result['episodes'].append(dict(world=truth,completed=bool(trace[-1]['post'] and trace[-1]['post']['task_completed']),trace=trace));save()
    print(json.dumps({**{k:v for k,v in result.items() if k!='episodes'},'completed':sum(x['completed'] for x in result['episodes'])},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=float,default=30.);p.add_argument('--max-checks',type=int,default=64);a=p.parse_args();run(a.source,a.output,a.budget,a.max_checks)
