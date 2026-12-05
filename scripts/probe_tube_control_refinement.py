#!/usr/bin/env python3
"""Tube-informed proposal + independent verification on previous 3 tasks.
Endpoint residuals are local proposal hints, NOT uniform robust bounds.
Integration resolution is refined without altering dynamics, goal or verifier.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from scipy.optimize import minimize
from rampd_core.curved_branch_reference import generate,INITIAL
from rampd_core.multistage_resource_planner import verify_candidate,search
from probe_continuous_public_control import path,state,slacks
from probe_multistage_velocity_planner import task_and_bank

def propose(task,z,padding):
 def constraints(q):
  vals=slacks(task,q);out=[];off=0
  for w in task['worlds']:
   n=2*len(task['worlds'][w]['resource_windows']);out.extend(vals[off:off+n]);out.extend(a-b for a,b in zip(vals[off+n:off+n+4],padding[0 if w in ('0','1') else 1]));off+=n+4
  return [a-q[3] for a in out]
 return minimize(lambda q:-q[3],z,bounds=[(0.,1.)]*3+[(-10,10)],constraints=[{'type':'ineq','fun':constraints}],method='SLSQP',options={'maxiter':80,'ftol':1e-10})

def probe(task,z,step):
 paths=[path(z[0],z[1],True),path(z[0],z[2],False)];aud=[];pads=[]
 for w,p in zip(('0','2'),paths):
  r=verify_candidate(task,INITIAL,p,generate(INITIAL,p,max_step_s=step),w);x,v,_=state(p,6);e=r['endpoint'];pads.append([max(0.,x-e[0][0]),max(0.,e[0][1]-x),max(0.,v-e[3][0]),max(0.,e[3][1]-v)]);aud.append({k:r[k] for k in ('status','endpoint','failed_slabs','terminal_axes','margin')})
 return paths,aud,pads

def run(source,out,limit=3):
 out.mkdir(parents=True,exist_ok=False);rows=[]
 for row in json.loads((source/'rows.json').read_text())[:limit]:
  task=row['task'];z=row['params'];bank=task_and_bank()[1];worlds=tuple(task['worlds']);record={'family':row['family'],'task':task,'trials':[]};start=time.perf_counter()
  step=.0078125;original=search(task,INITIAL,worlds,0,bank,first=False,max_step_s=step);p,a,pad=probe(task,z,step);record['fine_baseline']=original['status'];record['fine_nominal_paths']=a
  for i in range(3):
   r=propose(task,z,pad);z=r.x.tolist();p,a,pad=probe(task,z,step);record['trials'].append(dict(params=z,nominal_success=bool(r.success),path_audits=a,padding=pad));
   if all(x['status']=='PASS' for x in a):break
  added=search(task,INITIAL,worlds,0,p+bank,first=True,max_step_s=step);record.update(augmented=added['status'],policy=added['policy'],selected=added.get('selection'),seconds=time.perf_counter()-start);rows.append(record);(out/f"family_{row['family']}.json").write_text(json.dumps(record,allow_nan=False));print(row['family'],original['status'],added['status'],flush=True)
 (out/'rows.json').write_text(json.dumps(rows,allow_nan=False));s=dict(scope='DECLARED_TUBE_INFORMED_PROPOSAL_NOT_GENERAL_SC',tasks=len(rows),fine_baseline_certified=sum(r['fine_baseline'].startswith('CERTIFIED') for r in rows),augmented_certified=sum(r['augmented'].startswith('CERTIFIED') for r in rows),seconds=sum(r['seconds'] for r in rows),physical_authorization=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=3);a=p.parse_args();run(a.source,a.output,a.limit)
