#!/usr/bin/env python3
"""Nominal continuous amplitude proposal -> actual independent Native selection.
Straight six-second declared family only. No general continuous optimum claim."""
import argparse,json,sys,time
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from scipy.optimize import minimize_scalar,brentq
from rampd_core.multistage_resource_planner import search
from rampd_core.curved_branch_reference import INITIAL,GEOM
from probe_multistage_velocity_planner import task_and_bank

def controls(a,late):return tuple((float(j),0.) for j in ([-a,a,0,a,-a,0] if late else [-a,a,a,-a,0,0]))
def pos(p,t):
 x=0.;v=2.;a=0.
 for k,(j,_) in enumerate(p):
  dt=max(0.,min(1.,t-k));x+=v*dt+a*dt*dt/2+j*dt**3/6;v+=a*dt+j*dt*dt/2;a+=j*dt
 return x

def nominal(t,a):
 slack=[]
 for w,z in t['worlds'].items():
  p=controls(a,w in ('0','1'))
  for r in z['resource_windows']:
   lo,hi=r['x'];front=GEOM.center_offset_x_m+GEOM.length_m/2;back=GEOM.center_offset_x_m-GEOM.length_m/2
   for x,clock,sgn in ((lo-front,float(Fraction(r['open'])),1),(hi-back,float(Fraction(r['close'])),-1)):
    if not pos(p,0)<=x<=pos(p,6):return -100.
    hit=brentq(lambda q:pos(p,q)-x,0,6);slack.append(sgn*(hit-clock))
  # Scale metres by declared reference speed, giving seconds-equivalent proxy.
  slack.extend(((pos(p,6)-t['goal'][0][0])/2,(t['goal'][0][1]-pos(p,6))/2))
 return min(slack)

def run(out):
 out.mkdir(parents=True,exist_ok=False);rows=[]
 for idx,(opening,late_close,early_close) in enumerate([('19/16','6','11/2'),('9/8','6','11/2'),('5/4','6','23/4'),('19/16','6','21/4')]):
  t,bank=task_and_bank()
  for w,z in t['worlds'].items():z['resource_windows'][0]['open']=opening;z['resource_windows'][1]['close']=late_close if w in ('0','1') else early_close
  begin=time.perf_counter();res=minimize_scalar(lambda a:-nominal(t,a),bounds=(0.,1.),method='bounded',options={'xatol':1e-6});a=float(res.x);new=[controls(a,k) for k in (True,False)];opt_s=time.perf_counter()-begin
  base=search(t,INITIAL,tuple(t['worlds']),0,bank,first=False);added=search(t,INITIAL,tuple(t['worlds']),0,bank+new,first=False)
  rows.append(dict(family=idx,task=t,amplitude=a,nominal_success=bool(res.success),nominal_min_slack=nominal(t,a),optimization_s=opt_s,baseline_status=base['status'],augmented_status=added['status'],baseline_margin=base.get('selection',{}).get('best_margin'),augmented_margin=added.get('selection',{}).get('best_margin'),baseline_checks=base['checks'],augmented_checks=added['checks'],baseline_s=base['elapsed_s'],augmented_s=added['elapsed_s'],new_paths=new,new_records=[r for r in added['records'] if r['path'] in new],policy=added['policy']))
 (out/'rows.json').write_text(json.dumps(rows,allow_nan=False));summary=dict(scope='STRAIGHT_ONE_PARAMETER_NOMINAL_PROPOSAL_NATIVE_REPLAY_NOT_GENERAL_OPTIMUM',tasks=len(rows),base_certified=sum(r['baseline_status'].startswith('CERTIFIED') for r in rows),augmented_certified=sum(r['augmented_status'].startswith('CERTIFIED') for r in rows),meaningful_margin_improved=sum(r['augmented_margin'] is not None and (r['baseline_margin'] is None or r['augmented_margin']>r['baseline_margin']+1e-4) for r in rows),max_margin_change=max((r['augmented_margin']-r['baseline_margin'] for r in rows if r['baseline_margin'] is not None and r['augmented_margin'] is not None),default=0.),mean_optimization_s=sum(r['optimization_s'] for r in rows)/len(rows),formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
