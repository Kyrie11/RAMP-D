#!/usr/bin/env python3
"""Frozen factual weights, held-out CARLA log replay, CV estimated anchor.
No observed-current imputation; logged future only used after prediction.
Does not train, calibrate or authorize the independent support.
"""
import argparse,hashlib,json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.learning.public_track_inputs import build_track_inputs,build_estimated_anchor_inputs,local_candidate
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from probe_prediction_resource_planner import load_models

@torch.no_grad()
def run(a):
 p=a.source/'state_logs.json';s=json.loads((a.source/'summary.json').read_text());d=json.loads(p.read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'] and not d['cleanup_errors'] and d['scope']=='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION'
 torch.set_num_threads(1);base,_,_,receipt,_=load_models(a.persistent_run,a.feedback_run,a.factual_run);base.eval();rows=[];unchanged=0
 for ep in d['episodes']:
  fs=ep['frames']
  for k in (30,50,90,130,170):
   if k+30>=len(fs):continue
   t=fs[k]['time_s'];full=fs[k-10:k+1]
   x,m=build_track_inputs(full,'ego',d['map_segments'],mode='ORACLE_STATE_BASELINE',cutoff_time_s=t);ex,ey=m['origin'];h=m['yaw'];c,si=math.cos(h),math.sin(h)
   C=local_candidate([(ex,ey,(j+1)/10) for j in range(30)],m,x['dt']);truth=[]
   for f in fs[k+1:k+31]:
    q=next(a['state'] for a in f['actors'] if a['id']=='target');dx,dy=q[0]-ex,q[1]-ey;truth.append([c*dx+si*dy,-si*dx+c*dy])
   Y=torch.tensor(truth,dtype=torch.float32)
   for delay in (0,2,15):
    reg=PublicTrackRegistry();pack=[];pub=[]
    for j,f in enumerate(fs[:k+1]):
     actors=[]
     for q in f['actors']:
      if q['id']=='target' and j>k-delay:continue
      actors.append(q);pack.append(dict(source_time_s=f['time_s'],received_time_s=f['time_s'],actor=q,channel='EGO_LOCALIZATION' if q['id']=='ego' else 'DECLARED_VISIBILITY'))
     if j>=k-10:pub.append(dict(time_s=f['time_s'],actors=actors))
    reg.update(pack,t);xx,mm=build_estimated_anchor_inputs(pub,'ego',d['map_segments'],reg.snapshot(),cutoff_time_s=t,mode='TRACKED_PUBLIC');i=mm['actor_ids'].index('target');res=base(xx,C)
    if delay==0:
     b=base(x,C);assert torch.equal(b['xy'],res['xy']) and torch.equal(b['logits'],res['logits']);unchanged+=1
    else:assert not xx['history'][0,i,-1,9] and xx['anchor_is_estimate'][0,i]
    xy=res['xy'][0,:,i];w=res['logits'][0].softmax(-1);cv=xx['anchor_state'][0,i,:2]+xx['anchor_state'][0,i,4:6]*xx['dt'][0,:,None]
    anchor_true=x['history'][0,m['actor_ids'].index('target'),-1,:2]
    rows.append(dict(arm=ep['arm'],cutoff=k,age_s=delay/10,valid_history=int(xx['history'][0,i,:,9].sum()),anchor_error=float((xx['anchor_state'][0,i,:2]-anchor_true).norm()),mixture_expected_ade=float(((xy-Y).norm(dim=-1).mean(-1)*w).sum()),cv_ade=float((cv-Y).norm(dim=-1).mean()),estimated=bool(xx['anchor_is_estimate'][0,i])))
 result=dict(scope='FROZEN_FACTUAL_STATISTICAL_ESTIMATED_ANCHOR_CARLA_LOG_REPLAY_NOT_FULL_REA',source_sha256=s['sha256'],weights=receipt,normal_exact_matches=unchanged,rows=rows,means={str(age):{k:sum(r[k] for r in rows if r['age_s']==age)/sum(r['age_s']==age for r in rows) for k in ('anchor_error','mixture_expected_ade','cv_ade')} for age in (0,.2,1.5)},physical_authorization=False,training_allowed=False);a.output.write_text(json.dumps(result,indent=2));print(result['means'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
