#!/usr/bin/env python3
"""Actual captured prefix -> common prediction -> adaptive selector -> Native
-> numeric plant -> public history. No continued CARLA state or authority.
The only other actor is explicitly stationary in the declared task.
"""
import argparse,hashlib,json,math,sys,time
from copy import deepcopy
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
from rampd_core.curved_branch_reference import digest
import torch

def run(a):
 p=a.source/'state_logs.json';d=json.loads(p.read_text());s=json.loads((a.source/'summary.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'] and not d['cleanup_errors']
 torch.set_num_threads(1);b,pm,f,weights,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);cycle=ResourcePredictionCycle(b,pm,f,draws=a.draws,groups=groups);maps=d['map_segments'];polys=d['resource_polygons'];a.output.mkdir(parents=True,exist_ok=False);episodes=[]
 for ep in d['episodes'][:a.limit]:
    anchor=25 if ep['arm']!='slow' else 30;prefix=ep['frames'][anchor-10:anchor+1];task,initial,bank,world,receipt=construct(prefix,maps,polys);clock=prefix[-1]['time_s'];yaw=math.atan2(maps[0]['end'][1]-maps[0]['start'][1],maps[0]['end'][0]-maps[0]['start'][0]);z=next(x for x in prefix[-1]['actors'] if x['id']=='target');other=next(x for x in prefix[-1]['actors'] if x['id']=='ego')
    if a.bind_public_support:
        # In the declared numeric plant the parked other is exactly stationary.
        # Bounds and complete roster are scenario assumptions, not inferred CARLA facts.
        for w in task['worlds'].values():w['obstacles']=[]
    origin=world(0.,0.);c,s=math.cos(yaw),math.sin(yaw)
    def local_tracks(tracks):
        result=deepcopy(tracks)
        for r in result:
            x,y,h,vx,vy,L,W=r['actor']['state'];dx,dy=x-origin[0],y-origin[1]
            r['actor']['state']=[c*dx+s*dy,-s*dx+c*dy,h-yaw,c*vx+s*vy,-s*vx+c*vy,L,W]
        return result
    for mode in ('fixed','base','feedback','feedback_delayed'):
        reg=PublicTrackRegistry();packets=[];eng=ResourceExecution(task,initial,[sum(x)/2 for x in initial]);records=[]
        def publish(fr):
            for actor in fr['actors']:
                dt=.2 if mode=='feedback_delayed' and actor['id']!='target' else 0.
                packets.append(dict(source_time_s=fr['time_s'],received_time_s=fr['time_s']+dt,actor=actor,channel='EGO_LOCALIZATION' if actor['id']=='target' else 'DECLARED_VISIBILITY'))
        for fr in prefix:publish(fr)
        while eng.offset<task['horizon']:
            begin=time.perf_counter();k=eng.offset;t=clock+k;reg.update(packets,t);tracks=reg.snapshot();public=delivered_track_frames(packets,t,ego_id='target');binding=None
            if a.bind_public_support:
                binding=dict(tracks=local_tracks(tracks),bounds={'ego':dict(center_speed_cap_mps=0.,measurement_radius_m=.2,dimensions_upper_m=[other['state'][5]+.1,other['state'][6]+.1,3.],basis='DECLARED_NUMERIC_PARKED_ACTOR')},cutoff=t,mission_start=clock,roster=['target','ego'],roster_complete=True,ego_id='target',frame='DECLARED_TASK_LOCAL_METRES')
                receipt_support=eng.refresh_public_support(**binding)
                if receipt_support['task'] is None:raise ValueError('declared fixed roster fixture missing')
            prep=time.perf_counter()-begin
            r,work=plan_scored_cycle(eng,bank,public,maps,polys,world,None if mode=='fixed' else cycle,mode.replace('_delayed',''),max(0.,a.soft_seconds-prep),2,input_mode='TRACKED_PUBLIC' if mode=='feedback_delayed' else 'ORACLE_STATE_BASELINE')
            work.update(preparation_s=prep,total_s=time.perf_counter()-begin,soft_budget_s=a.soft_seconds,soft_budget_overrun=time.perf_counter()-begin>a.soft_seconds)
            row=dict(offset=k,status=r['status'],tracks=tracks,work=work,public_registry_scope='RECEIVED_TRACKS_NOT_COMPLETE_ALLOWABLE_SUPPORT',declared_support_scope='CONDITIONAL_DECLARED_NUMERIC_ROSTER_BOUND' if binding else 'FIXED_NUMERIC_TASK_NOT_DERIVED_FROM_REGISTRY',checks=r['checks'],integrations=r['integrations'],policy=r['policy'],control=r.get('control'),initial=eng.initial)
            if binding:row.update(support_inputs=binding,bound_task=eng.task,bound_task_digest=digest(eng.task))
            if r['policy'] is None:records.append(row);break
            for w,x in r['policy'].items():
                if verify_candidate(eng.task,eng.initial,x['path'],x['certificates'],w,k)['status']!='PASS':raise ValueError('fresh independent replay')
            samples={};end,_=plant(eng.point,r['control'],(0.,0.),r['certificate'],public_samples=samples)
            for dt,x in sorted(samples.items()):
                px,py=world(x[0],x[1]);th=yaw+x[2];state=[px,py,th,x[3]*math.cos(th),x[3]*math.sin(th),*z['state'][5:]];publish(dict(time_s=clock+k+dt,actors=[dict(id='target',category=z['category'],state=state),other]))
            row.update(post=eng.observe(k+1,end,'SILENCE'),numeric_samples=samples);records.append(row)
        episodes.append(dict(arm=ep['arm'],mode=mode,task=task,initial=initial,records=records,completed=eng.offset==task['horizon']))
 (a.output/'episodes.json').write_text(json.dumps(episodes,allow_nan=False));summary=dict(scope='ACTUAL_PREFIX_DECLARED_NUMERIC_PLANT_ONLY',weights=weights,episodes=len(episodes),completed=sum(e['completed'] for e in episodes),cycles=sum(len(e['records']) for e in episodes),modes={m:dict(completed=sum(e['completed'] for e in episodes if e['mode']==m),mean_cycle_s=sum(r['work']['total_s'] for e in episodes if e['mode']==m for r in e['records'])/sum(len(e['records']) for e in episodes if e['mode']==m),prediction_calls=sum(r['work']['prediction_work'].get('encoder_calls',0) for e in episodes if e['mode']==m for r in e['records'])) for m in ('fixed','base','feedback','feedback_delayed')},formal_sc=False,online_allowed=False,training_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--draws',type=int,default=8);p.add_argument('--limit',type=int,default=1);p.add_argument('--soft-seconds',type=float,default=5.);p.add_argument('--bind-public-support',action='store_true');p.add_argument('--output',type=Path,required=True);run(p.parse_args())
