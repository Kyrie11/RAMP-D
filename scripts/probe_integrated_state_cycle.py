#!/usr/bin/env python3
"""Actual captured prefix -> common prediction -> adaptive selector -> Native
-> numeric plant -> public history. No continued CARLA state or authority.
The only other actor is explicitly stationary in the declared task.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from probe_logged_state_planner import construct
from probe_prediction_resource_planner import load_models
from probe_carla_planner_actuation import plan_scored_cycle
from replay_curved_execution import plant
from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
from rampd_core.learning.public_track_inputs import delivered_track_frames
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from rampd_core.multistage_resource_planner import ResourceExecution,verify_candidate
import torch

def run(a):
 p=a.source/'state_logs.json';d=json.loads(p.read_text());s=json.loads((a.source/'summary.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'] and not d['cleanup_errors']
 torch.set_num_threads(1);b,pm,f,weights,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);cycle=ResourcePredictionCycle(b,pm,f,draws=a.draws,groups=groups);maps=d['map_segments'];polys=d['resource_polygons'];a.output.mkdir(parents=True,exist_ok=False);episodes=[]
 for ep in d['episodes'][:a.limit]:
    anchor=25 if ep['arm']!='slow' else 30;prefix=ep['frames'][anchor-10:anchor+1];task,initial,bank,world,receipt=construct(prefix,maps,polys);clock=prefix[-1]['time_s'];yaw=math.atan2(maps[0]['end'][1]-maps[0]['start'][1],maps[0]['end'][0]-maps[0]['start'][0]);z=next(x for x in prefix[-1]['actors'] if x['id']=='target');other=next(x for x in prefix[-1]['actors'] if x['id']=='ego')
    for mode in ('fixed','base','feedback','feedback_delayed'):
        reg=PublicTrackRegistry();packets=[];eng=ResourceExecution(task,initial,[sum(x)/2 for x in initial]);records=[]
        def publish(fr):
            for actor in fr['actors']:
                dt=.2 if mode=='feedback_delayed' and actor['id']!='target' else 0.
                packets.append(dict(source_time_s=fr['time_s'],received_time_s=fr['time_s']+dt,actor=actor,channel='EGO_LOCALIZATION' if actor['id']=='target' else 'DECLARED_VISIBILITY'))
        for fr in prefix:publish(fr)
        while eng.offset<task['horizon']:
            k=eng.offset;t=clock+k;reg.update(packets,t);tracks=reg.snapshot();public=delivered_track_frames(packets,t,ego_id='target');r,work=plan_scored_cycle(eng,bank,public,maps,polys,world,None if mode=='fixed' else cycle,mode.replace('_delayed',''),a.soft_seconds,2,input_mode='TRACKED_PUBLIC' if mode=='feedback_delayed' else 'ORACLE_STATE_BASELINE')
            row=dict(offset=k,status=r['status'],tracks=tracks,work=work,public_registry_scope='RECEIVED_TRACKS_NOT_COMPLETE_ALLOWABLE_SUPPORT',declared_support_scope='FIXED_NUMERIC_TASK_NOT_DERIVED_FROM_REGISTRY',checks=r['checks'],integrations=r['integrations'],policy=r['policy'],control=r.get('control'),initial=eng.initial)
            if r['policy'] is None:records.append(row);break
            for w,x in r['policy'].items():
                if verify_candidate(task,eng.initial,x['path'],x['certificates'],w,k)['status']!='PASS':raise ValueError('fresh independent replay')
            samples={};end,_=plant(eng.point,r['control'],(0.,0.),r['certificate'],public_samples=samples)
            for dt,x in sorted(samples.items()):
                px,py=world(x[0],x[1]);th=yaw+x[2];state=[px,py,th,x[3]*math.cos(th),x[3]*math.sin(th),*z['state'][5:]];publish(dict(time_s=clock+k+dt,actors=[dict(id='target',category=z['category'],state=state),other]))
            row.update(post=eng.observe(k+1,end,'SILENCE'),numeric_samples=samples);records.append(row)
        episodes.append(dict(arm=ep['arm'],mode=mode,task=task,initial=initial,records=records,completed=eng.offset==task['horizon']))
 (a.output/'episodes.json').write_text(json.dumps(episodes,allow_nan=False));summary=dict(scope='ACTUAL_PREFIX_DECLARED_NUMERIC_PLANT_ONLY',weights=weights,episodes=len(episodes),completed=sum(e['completed'] for e in episodes),cycles=sum(len(e['records']) for e in episodes),modes={m:dict(completed=sum(e['completed'] for e in episodes if e['mode']==m),mean_cycle_s=sum(r['work']['total_s'] for e in episodes if e['mode']==m for r in e['records'])/sum(len(e['records']) for e in episodes if e['mode']==m),prediction_calls=sum(r['work']['prediction_work'].get('encoder_calls',0) for e in episodes if e['mode']==m for r in e['records'])) for m in ('fixed','base','feedback','feedback_delayed')},formal_sc=False,online_allowed=False,training_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--draws',type=int,default=8);p.add_argument('--limit',type=int,default=1);p.add_argument('--soft-seconds',type=float,default=5.);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
