#!/usr/bin/env python3
"""Paired complete-case review; scene bootstrap, not independent test evidence."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from audit_real_resource_joint import aggregate

def run(source,out):
 s=json.loads((source/'summary.json').read_text());p=source/'actor_rows.jsonl'
 if hashlib.sha256(p.read_bytes()).hexdigest()!=s['actor_rows_sha256']:raise ValueError('raw row bytes')
 by=defaultdict(dict)
 for r in map(json.loads,p.open()):
    key=(r['scene'],r['source_digest'],r['resource_id'],r['key']);m=r['model'];v=by[key]
    if m in v:raise ValueError('duplicate row')
    truth=r['sampled_contact_truth'];H=len(truth)-1
    if H<1 or any(type(z)!=bool for z in truth):raise ValueError('truth')
    for name in ('enter','release'):
        z=next((j for j,(a,b) in enumerate(zip(truth,truth[1:]),1) if (not a and b if name=='enter' else a and not b)),0)
        q=np.array(r[name+'_cdf']);
        if r[name+'_truth']!=z or q.shape!=(H,) or not np.isfinite(q).all() or (q< -1e-8).any() or (q>1+1e-8).any() or (np.diff(q)<-1e-8).any():raise ValueError('event contract')
    q=np.array(r['occupancy_prob']);
    if q.shape!=(H+1,) or not np.isfinite(q).all() or (q< -1e-8).any() or (q>1+1e-8).any() or r['initial_truth']!=truth[0] or r['occupied_end_truth']!=truth[-1]:raise ValueError('occupancy contract')
    v[m]=r
 models=('base','sample_pre','sample_post','logged_xy_pose_proxy');rr={m:[] for m in models};scene=defaultdict(list)
 def errors(r):
    H=len(r['enter_cdf']);t=np.arange(1,H+1);a=[]
    for name in ('enter','release'):
        y=r[name+'_truth'];q=np.array(r[name+'_cdf']);a.append(np.mean((q-((y>0)&(t>=y)))**2))
    a.append(np.mean((np.array(r['occupancy_prob'][1:])-r['sampled_contact_truth'][1:])**2));return np.array(a)
 for k,v in by.items():
    if set(v)!=set(models) or any(r['sampled_contact_truth']!=v['base']['sampled_contact_truth'] for r in v.values()):raise ValueError('unpaired truth')
    for m in models:rr[m].append(v[m])
    scene[k[0]].append((errors(v['sample_post'])-errors(v['sample_pre']),v['base']['release_truth']>0))
 metrics={m:aggregate(z) for m,z in rr.items()}
 if any(abs(metrics[m]['occupancy_brier']-s['models'][m]['occupancy_brier'])>1e-10 for m in models):raise ValueError('summary disagreement')
 sums=np.array([np.array([d for d,y in z]).sum(0) for z in scene.values()]);n=np.array([len(z) for z in scene.values()]);rng=np.random.default_rng(7);ix=rng.integers(0,len(n),size=(10000,len(n)));boot=sums[ix].sum(1)/n[ix].sum(1)[:,None]
 report=dict(scope='PAIRED_REUSED_DEV_COMPLETE_CASE_NOT_CAUSAL',rows=len(by),scenes=len(scene),metrics=metrics,delta={name:dict(mean=float(sums[:,i].sum()/n.sum()),changed_rows=int(sum(abs(d[i])>1e-12 for z in scene.values() for d,y in z)),changed_scenes=sum(any(abs(d[i])>1e-12 for d,y in z) for z in scene.values()),scene_bootstrap95=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,name in enumerate(('enter_cdf','release_cdf','occupancy'))},release_positive_delta=float(np.mean([d[1] for z in scene.values() for d,y in z if y])),release_negative_delta=float(np.mean([d[1] for z in scene.values() for d,y in z if not y])),source_sha256=s['actor_rows_sha256'],counts=s['counts']);out.write_text(json.dumps(report,indent=2,allow_nan=False));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
