#!/usr/bin/env python3
"""Real captured CARLA state history -> existing checkpoint -> resource events.
Offline Oracle state input, future target labels only after inference. Ego is
stationary by experiment; query its constant candidate path, not future truth.
"""
import argparse,json,hashlib,sys,math
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from shapely.geometry import MultiPoint,Polygon
from rampd_core.learning.public_track_inputs import build_track_inputs,local_candidate
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments
from rampd_core.learning.task_world_selection import sampled_resource_events,resource_event_mass
from rampd_core.learning.resource_sequence_contract import sequence_receipt
from audit_real_resource_joint import score_events,aggregate
from probe_prediction_resource_planner import load_models

@torch.no_grad()
def run(a):
    p=a.source/'state_logs.json';s=json.loads((a.source/'summary.json').read_text());d=json.loads(p.read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['scope']!='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION':raise ValueError('source')
    torch.set_num_threads(1);base,pm,fm,identity,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);base.eval();pm.eval();fm.eval();rows=defaultdict(list);extra=defaultdict(Counter)
    polygons={k:Polygon(v) for k,v in d['resource_polygons'].items()};a.output.mkdir(parents=True,exist_ok=False)
    for ep in d['episodes']:
        fs=ep['frames'];offline=ep['offline_records']
        for k in ((10,30,50,69,90,130,170) if a.extended_anchors else (10,30,50,69)):
            if k+30>=len(fs):continue
            X,m=build_track_inputs(fs[k-10:k+1],'ego',d['map_segments'],mode='ORACLE_STATE_BASELINE',cutoff_time_s=fs[k]['time_s']);ex,ey=m['origin'];h=m['yaw'];c,si=math.cos(h),math.sin(h)
            region={rid:[[c*(x-ex)+si*(y-ey),-si*(x-ex)+c*(y-ey)] for x,y in p] for rid,p in d['resource_polygons'].items()}
            C=local_candidate([(ex,ey,(j+1)/10) for j in range(30)],m,X['dt']);enc=base.encode_scene(X);b=base.decode_candidate(X,enc,C);pp=pm.decode_candidate(X,enc,C,feature_groups=groups);prop,sample=sample_joint_assignments(pp,draws=a.draws,seed=11);f=fm.refine_worlds(X,C,prop,encoded=enc)
            if f['assignments']!=sample['assignments']:raise ValueError('assignment binding')
            i=m['actor_ids'].index('target');truth={}
            for rid,poly in polygons.items():
                truth[f'resource:{rid}:{i}']=[bool(MultiPoint(next(g['projected_vertices'] for g in r['offline_geometry'] if g['id']=='target')).convex_hull.intersects(poly)) for r in offline[k:k+31]]
            for model,(xy,w) in {'base':(b['xy'],b['logits'][0].double().softmax(-1).tolist()),'pre':(torch.stack([z['xy'] for z in prop['worlds']])[None],sample['empirical_weights']),'post':(f['xy'],sample['empirical_weights'])}.items():
                ev=sampled_resource_events(xy,X,region,[i],heading_policy='velocity_proxy');mass=resource_event_mass(ev,w,0.);rr=score_events(ev,w,truth,mass=mass)
                for r in rr:
                    key=r['key'];t=sequence_receipt(truth[key]);q=mass[key];pred=next((j for j,v in enumerate(r['release_cdf'],1) if v>=.5),0);actual=r['release_truth'];tag='NONE' if not pred and not actual else 'MISSED' if not pred else 'UNOBSERVED' if not actual else 'EARLY' if pred<actual else 'LATE' if pred>actual else 'MATCHED';extra[model][tag]+=1;extra[model]['predicted_reentry_at_half']+=q['reentry_after_release'][0]>=.5;extra[model]['true_reentry']+=t['reentry_allowed'][0]
                    r.update(arm=ep['arm'],anchor=k,model=model,clear_suffix_probability=[v[0] for v in q['clear_sampled_suffix']],reentry_probability=q['reentry_after_release'][0],world_occupancy=ev[key]['sampled_occupancy'],weights=w,world_ids=list(range(len(w))) if model=='base' else sample['assignments'],clear_suffix_truth=t['clear_suffix_lower']);rows[model].append(r)
    (a.output/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for rs in rows.values() for r in rs));summary=dict(scope='CARLA_ORACLE_LOG_CONDITIONAL_PREDICTION_REVIEW_NOT_POPULATION',models={k:dict(**aggregate(rs),release_timing=dict(extra[k]),clear_suffix_brier=sum(sum((p-y)**2 for p,y in zip(r['clear_suffix_probability'],r['clear_suffix_truth']))/len(r['clear_suffix_truth']) for r in rs)/len(rs)) for k,rs in rows.items()},weights=identity,source_sha256=s['sha256'],extended_anchors=a.extended_anchors,formal_sc=False,training_allowed=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--draws',type=int,default=16);p.add_argument('--extended-anchors',action='store_true');p.add_argument('--output',type=Path,required=True);run(p.parse_args())
