#!/usr/bin/env python3
"""Episode-group held-out empirical ARX diagnostic. Never a disturbance bound."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from audit_ackermann_calibration import run as audit

def run(train,holdout):
    def load(paths):
        out=[];seen=set();receipt=None
        for p in paths:
            a=audit(p);d=json.loads((p/'trace.json').read_text());identity=(d['source']['opendrive_sha256'],d['source']['weather_raw'],d['controller_settings'],d['ackermann_internal_acceleration_limit'])
            if receipt is None:receipt=identity
            if receipt!=identity or a['status']!='CALIBRATION_SAMPLES_RECORDED_NOT_BOUND' or not a['samples'] or a['source_sha256'] in seen:raise ValueError('calibration identity or incomplete episode')
            seen.add(a['source_sha256']);prev=d['calibration'][0]['before']['speed_mps'];es=0.;x=[];y=[]
            for r,q in zip(d['calibration'],a['samples']):
                target=r['desired_speed'];x.append([es,target-prev]);es=q['speed_error_mps'];y.append(es);prev=target
            out.append(dict(profile=a['profile'],trace_sha256=a['source_sha256'],features=x,targets=y))
        return out,seen,receipt
    tr,ts,ti=load(train);va,vs,vi=load(holdout)
    if not tr or not va or ts&vs or ti!=vi:raise ValueError('split or controller identity')
    x=np.asarray([v for r in tr for v in r['features']]);y=np.asarray([v for r in tr for v in r['targets']]);coef,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    if rank<2:raise ValueError('response parameters unidentifiable')
    def metrics(rows):
        one=[];roll=[];zero=[]
        for r in rows:
            a=np.asarray(r['features']);b=np.asarray(r['targets']);one.extend((a@coef-b).tolist());e=0.
            for delta,t in zip(a[:,1],b):e=coef[0]*e+coef[1]*delta;roll.append(float(e-t));zero.append(float(t))
        def stat(v):return dict(n=len(v),mae=float(np.mean(np.abs(v))),max_abs=float(np.max(np.abs(v))))
        return dict(one_step=stat(one),recursive=stat(roll),zero_error_baseline=stat(zero))
    return dict(scope='EMPIRICAL_SPEED_ERROR_ARX_NOT_CONTINUOUS_OR_BOUND',alpha=float(coef[0]),beta=float(coef[1]),train_profiles=[r['profile'] for r in tr],heldout_profiles=[r['profile'] for r in va],train_trace_hashes=sorted(ts),heldout_trace_hashes=sorted(vs),training=metrics(tr),holdout=metrics(va),physical_authorization=False,training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,nargs='+',required=True);p.add_argument('--holdout',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.train,a.holdout);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(r)
