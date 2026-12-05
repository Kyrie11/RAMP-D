#!/usr/bin/env python3
"""Held-out whole-command-sequence empirical response model; not a tube bound."""
import argparse,json,hashlib,math,sys
from pathlib import Path
import numpy as np
from audit_actuator_transition_matrix import run as receipt

def run(source):
 rows,meta=receipt(source);by={}
 for r in rows:by.setdefault(r['arm'],[]).append(r)
 # AA is a duplicate, reverse lacks actual useful motion; keep both out of fits.
 arms=['drive','brake_restart','slow','turn','pulse_A','pulse_B','combined'];results=[]
 def data(arm,lag):
  z=by[arm];X=[];Y=[]
  for k in range(1,len(z)):
   r=z[k];u=r['control'];p=z[k-1];v=r['v_before'];x=[1.,v,u['throttle'],u['brake'],u['steer'],v*u['throttle'],v*u['brake']]
   if lag:x += [p['fd_acceleration'],p['control']['throttle'],p['control']['brake']]
   X.append(x);Y.append(r['fd_acceleration'])
  return np.array(X),np.array(Y)
 for arm in arms:
  y=data(arm,False)[1];rr={'arm':arm,'samples':len(y),'zero_acceleration_mae':float(np.mean(abs(y)))}
  for lag in (False,True):
   x,t=data(arm,lag);pairs=[data(a,lag) for a in arms if a!=arm];a=np.concatenate([z[0] for z in pairs]);b=np.concatenate([z[1] for z in pairs]);reg=np.eye(a.shape[1])*.1;reg[0,0]=0;w=np.linalg.solve(a.T@a+reg,a.T@b);err=x@w-t;rr['lagged' if lag else 'static']=dict(mae=float(np.mean(abs(err))),p95_abs=float(np.quantile(abs(err),.95)),max_abs=float(max(abs(err))))
  results.append(rr)
 return dict(scope='HELD_OUT_COMMAND_PROFILE_ONE_STEP_EMPIRICAL_NOT_CONTINUOUS_BOUND',source_sha256=meta['source_sha256'],excluded=['pulse_AA','reverse_reentry'],rows=results,mean_mae={k:float(np.mean([r[k]['mae'] for r in results])) for k in ('static','lagged')},zero_mean_mae=float(np.mean([r['zero_acceleration_mae'] for r in results])),physical_authorization=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print(r['mean_mae'])
