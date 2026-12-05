#!/usr/bin/env python3
"""Constructed finite-support straight tasks with non-grid continuous controls.
Nominal proposals are not certificates. Full Native search is the acceptance.
Not a general optimizer or naturally sampled benchmark.
"""
import argparse, json,sys,time,math
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from scipy.optimize import minimize
from rampd_core.multistage_resource_planner import search,check_public,verify_candidate
from rampd_core.curved_branch_reference import INITIAL,GEOM,generate
from probe_multistage_velocity_planner import task_and_bank

def path(a,b,late):return tuple((float(j),0.) for j in ([-a,a,0,b,-b,0] if late else [-a,a,b,-b,0,0]))
def state(p,t):
 x=0.;v=2.;a=0.
 for k,(j,_) in enumerate(p):
  dt=max(0.,min(1.,t-k));x+=v*dt+a*dt*dt/2+j*dt**3/6;v+=a*dt+j*dt*dt/2;a+=j*dt
 return x,v,a

def slacks(task,z):
 out=[];front=GEOM.center_offset_x_m+GEOM.length_m/2;back=GEOM.center_offset_x_m-GEOM.length_m/2
 for w,r in task['worlds'].items():
  p=path(z[0],z[1 if w in ('0','1') else 2],w in ('0','1'))
  for q in r['resource_windows']:
   lo,hi=q['x'];a,b=map(lambda k:float(Q(q[k])),('open','close'))
   # If window already opens at zero, initial absence is required by planner.
   out.extend([lo-front-state(p,a)[0],state(p,b)[0]+back-hi])
  x,v,_=state(p,6);out.extend([x-task['goal'][0][0],task['goal'][0][1]-x,v-task['goal'][3][0],task['goal'][3][1]-v])
 return out

def run(out):
 out.mkdir(parents=True,exist_ok=False);rows=[]
 for k,a in enumerate((.25,.7,.85)):
  task,bank=task_and_bank();p=[path(a,a,True),path(a,a,False)];x=[state(q,6)[0] for q in p];task['goal'][0]=[min(x)-.10,max(x)+.10];task['goal'][3]=[1.94,2.06]
  # Broad resource windows make the narrow terminal target the distinguishing
  # factor; this is intentionally a constructed reach-target experiment.
  for w,r in task['worlds'].items():
   for q in r['resource_windows']:q['open']='0';q['close']='6'
  t=time.perf_counter();res=minimize(lambda z:-z[3], [.5,.5,.5,-1.],bounds=[(0.,1.)]*3+[(-10,10)],constraints=[{'type':'ineq','fun':lambda z:[v-z[3] for v in slacks(task,z)]}],method='SLSQP',options={'maxiter':80,'ftol':1e-10});elapsed=time.perf_counter()-t
  z=res.x;new=[path(z[0],z[1],True),path(z[0],z[2],False)];base=search(task,INITIAL,tuple(task['worlds']),0,bank,first=False);added=search(task,INITIAL,tuple(task['worlds']),0,bank+new,first=False)
  if added['policy']:check_public(task,tuple(task['worlds']),{w:r['path'] for w,r in added['policy'].items()},0)
  audits=[]
  for w,q in zip(('0','2'),new):
   r=verify_candidate(task,INITIAL,q,generate(INITIAL,q),w);audits.append({k:r[k] for k in ('status','physical_prefix_certified','terminal_accepted','terminal_axes','endpoint','failed_slabs')})
  rows.append(dict(path_audits=audits,task=task,family=k,nominal_success=bool(res.success),params=z.tolist(),nominal_min_slack=min(slacks(task,z)),optimizer_s=elapsed,base_status=base['status'],augmented_status=added['status'],base_selection=base.get('selection'),augmented_selection=added.get('selection'),new_paths=new,base_checks=base['checks'],augmented_checks=added['checks'],policy=added['policy']))
 (out/'rows.json').write_text(json.dumps(rows,allow_nan=False));s=dict(scope='CONSTRUCTED_STRAIGHT_TERMINAL_TARGET_PROPOSAL_NOT_GENERAL_SC',tasks=len(rows),base_certified=sum(r['base_status'].startswith('CERTIFIED') for r in rows),augmented_certified=sum(r['augmented_status'].startswith('CERTIFIED') for r in rows),nominal_success=sum(r['nominal_success'] for r in rows),formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
