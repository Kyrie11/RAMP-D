#!/usr/bin/env python3
"""Actual historical SUMO states -> target-level model -> sampled resource audit.
Logged ego path is an OFFLINE conditional query, not an online forecast input.
Straight road, declared lateral proxy; no actual perception or safety support.
"""
import argparse,json,sys,math,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.learning.public_track_inputs import build_track_inputs,local_candidate
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments
from rampd_core.learning.task_world_selection import sampled_resource_events,resource_event_mass
from rampd_core.learning.resource_sequence_contract import sequence_receipt
from rampd_core.learning.resource_partial_labels import sampled_exit_receipt
from audit_sumo_pair_evidence import audit
from audit_real_resource_joint import score_events,aggregate
from probe_prediction_resource_planner import load_models

@torch.no_grad()
def run(sources,persistent,feedback,factual,out,draws):
 torch.set_num_threads(1);base,pm,fm,identity,groups=load_models(persistent,feedback,factual);base.eval();pm.eval();fm.eval();rows={k:[] for k in ('base','pre','post')};stats=Counter();start=time.perf_counter()
 # Chosen before inference, fixed geometry spanning the declared straight lane.
 intervals={'r1':(55.,60.),'r2':(65.,70.)};mapseg=[dict(id='lane',kind='lane',start=[0.,0.],end=[1000.,0.],successors=0,predecessors=0),*[dict(id=f'edge{i}',kind='road_edge',start=[0.,y],end=[1000.,y],successors=0,predecessors=0) for i,y in enumerate((-1.6,1.6))]]
 for src in sources:
  _,e=audit(src);L=e['vehicle_length_m'];hist=e['history'];stats['pairs']+=1
  if hist is None or abs(e['dt']-.1)>1e-8:raise ValueError('history/clock')
  for arm in ('A','B'):
   trace=json.loads((src/(arm+'.json')).read_text());seq=hist[:-1]+trace
   for anchor in (20,50):
    idx=len(hist)-1+anchor;H=30
    if idx+H>=len(seq):raise ValueError('query horizon')
    frames=[dict(time_s=r['time_s'],actors=[dict(id=i,category='vehicle',state=[z[0],0.,0.,z[1],0.,L,1.8]) for i,z in r['state'].items()]) for r in seq[max(0,idx-10):idx+1]]
    x,meta=build_track_inputs(frames,'ego',mapseg,horizon=H,mode='ORACLE_STATE_BASELINE',cutoff_time_s=seq[idx]['time_s']);ex=meta['origin'][0];polys={k:[(a-ex,-1.6),(b-ex,-1.6),(b-ex,1.6),(a-ex,1.6)] for k,(a,b) in intervals.items()}
    future=seq[idx+1:idx+H+1];c=local_candidate([(r['state']['ego'][0],0.,(j+1)*.1) for j,r in enumerate(future)],meta,x['dt']);z=base.encode_scene(x);base_pred=base.decode_candidate(x,z,c);p=pm.decode_candidate(x,z,c,feature_groups=groups);prop,sample=sample_joint_assignments(p,draws=draws,seed=11);f=fm.refine_worlds(x,c,prop,encoded=z)
    if f['assignments']!=sample['assignments']:raise ValueError('sample identity')
    pre=torch.stack([z['xy'] for z in prop['worlds']])[None];truth={}
    for i,actor in enumerate(meta['actor_ids']):
     if i==0:continue
     for name,(a,bound) in intervals.items():
      bits=[r['state'][actor][0]+L/2>=a and r['state'][actor][0]-L/2<=bound for r in seq[idx:idx+H+1]];truth[f'resource:{name}:{i}']=bits;rel=sampled_exit_receipt(bits);stats['actual_first_release']+=int(rel['first_exit_allowed'][0]>0);stats['actual_first_enter']+=int(any(not a and b for a,b in zip(bits,bits[1:])));stats['reentry_after_release']+=int(any(not a and b for a,b in zip(bits[rel['first_exit_allowed'][0]:],bits[rel['first_exit_allowed'][0]+1:])) if rel['first_exit_allowed'][0]>0 else False)
    pred={'base':(base_pred['xy'],base_pred['logits'][0].double().softmax(-1).tolist()),'pre':(pre,sample['empirical_weights']),'post':(f['xy'],sample['empirical_weights'])}
    for k,(xy,w) in pred.items():
     ev=sampled_resource_events(xy,x,polys,[1,2],heading_policy='velocity_proxy');rr=score_events(ev,w,truth)
     mass=resource_event_mass(ev,w,0.)
     for r in rr:
      q=mass[r['key']];r.update(pair=src.name,arm=arm,anchor=anchor,actor_ids=meta['actor_ids'],world_occupancy=ev[r['key']]['sampled_occupancy'],weights=w,world_ids=list(range(len(w))) if k=='base' else sample['assignments'],clear_suffix_probability=[v[0] for v in q['clear_sampled_suffix']],clear_suffix_truth=sequence_receipt(truth[r['key']])['clear_suffix_lower'],reentry_probability=q['reentry_after_release'][0])
     rows[k].extend(rr)
    stats['queries']+=1;stats['complete_history_queries']+=int(meta['missing_history_slots']==0)
 out.mkdir(parents=True,exist_ok=False);(out/'rows.jsonl').write_text(''.join(json.dumps(dict(model=k,**r),allow_nan=False)+'\n' for k,rr in rows.items() for r in rr));report=dict(scope='HISTORICAL_SUMO_ORACLE_STATE_OFFLINE_LOGGED_EGO_QUERY_NOT_SENSOR_OR_CAUSAL_GENERALIZATION',stats=dict(stats),models={k:aggregate(v) for k,v in rows.items()},weights=identity,draws=draws,elapsed_s=time.perf_counter()-start,formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,nargs='+',required=True);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--draws',type=int,default=16);a=p.parse_args();run(a.source,a.persistent_run,a.feedback_run,a.factual_run,a.output,a.draws)
