#!/usr/bin/env python3
"""CARLA actual target-level prefix -> REA ranking -> continuous shadow planner.
The logged target becomes ego. Straight-lane projection and synthetic resource
windows are explicitly declared; no claim of real vehicle or map certification.
No future logged state, hidden actor, or ground-truth outcome is used in search.
"""
import argparse,json,sys,hashlib,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from straight_shadow_anchor import anchor_diagnostics


def construct(frames,map_segments,polygons,*,horizon=9):
    f=frames[-1];a={z['id']:z['state'] for z in f['actors']}
    lane=next(z for z in map_segments if z['kind']=='lane');o=lane['start'];dx,dy=[lane['end'][i]-o[i] for i in range(2)];length=math.hypot(dx,dy);ux,uy=dx/length,dy/length
    def local(x,y):return ((x-o[0])*ux+(y-o[1])*uy,-(x-o[0])*uy+(y-o[1])*ux)
    def world(x,y):return (o[0]+ux*x-uy*y,o[1]+uy*x+ux*y)
    diag=anchor_diagnostics(frames,map_segments,polygons)
    x,y,v,acc,yaw=(diag[k] for k in ('projected_x','lateral_m','speed_mps','acceleration_fd_mps2','yaw_rad'));L,W=a['target'][5:]
    if diag['violations']:raise ValueError('outside declared straight shadow operating range: '+json.dumps(diag['violations'],allow_nan=False))
    if not diag['eligible']:raise ValueError('shadow starts at/after first resource: '+str(diag['resource_headroom_m']))
    res=[];road=[[0.,length],[-1.8,1.8]]
    for rid,poly in polygons.items():
        pts=[local(*z) for z in poly];lo,hi=min(z[0] for z in pts),max(z[0] for z in pts)
        if x+L/2+.02>=lo:raise ValueError('shadow starts at/after first resource')
        res.append(dict(id=rid,x=[lo,hi],open='0',close=str(horizon)))
    res.sort(key=lambda z:z['x'][0]);ex,ey=local(*a['ego'][:2]);el,ew=a['ego'][5:]
    # In this isolated declared proxy, the second vehicle is stationary and
    # its outer rectangle is deliberately expanded; not inferred certification.
    obstacle=dict(obstacle=[[ex-el/2-.2,ex+el/2+.2],[ey-ew/2-.2,ey+ew/2+.2]])
    task=dict(horizon=horizon,declared_complete=True,road=road,goal=[[res[-1]['x'][1]+L/2+.1,length-L/2-.1],[-.5,.5],[-.01,.01],[.1,3.95],[-.1,.1],[-.01,.01]],geometry=dict(length_m=L,width_m=W,center_offset_x_m=0.,center_offset_y_m=0.),center_reference_straight_only=True,worlds={'declared_stationary_other':dict(observations=['SILENCE']*horizon,obstacles=[obstacle],resource_windows=res)})
    initial=[[x-.005,x+.005],[y-.005,y+.005],[0.,0.],[v,v],[acc,acc],[0.,0.]]
    # Zero steering, first segment cancels measured acceleration estimate.
    # No arbitrary control clipping; verifier rejects paths outside limits.
    paths=[]
    for j in (0.,-.25,.25,-.5,.5):
        us=[-acc,j,-j]+[0.]*(horizon-3);paths.append(tuple((q,0.) for q in us))
    return task,initial,paths,world,dict(projected_x=x,projected_y=y,measured_longitudinal_speed=v,finite_difference_acceleration=acc,measured_yaw_residual=yaw,lateral_speed=-uy*a['target'][3]+ux*a['target'][4],scope='DECLARED_STRAIGHT_CENTER_PROXY_NOT_ACTUATOR_CALIBRATION')


def predict_score(cycle,frames,maps,polys,initial,paths,world,improved,*,input_mode="ORACLE_STATE_BASELINE",point=None,prepared=None,deadline=None,forecast=None,stale_extra=None,resource_history=None):
    from rampd_core.learning.public_track_inputs import build_track_inputs,local_candidate
    H=min(30,10*len(paths[0]));x,meta=prepared if prepared is not None else build_track_inputs(frames,'target',maps,horizon=H,mode=input_mode,cutoff_time_s=frames[-1]['time_s'])
    if x['dt'].shape[1]!=H:raise ValueError('prepared forecast horizon')
    if point is None:point=[sum(z)/2 for z in initial]
    if len(point)!=6 or any(not lo<=v<=hi for v,(lo,hi) in zip(point,initial)):raise ValueError('scoring point outside support')
    ex,ey=meta['origin'];h=meta['yaw'];c,s=math.cos(h),math.sin(h)
    region={r:[[c*(p[0]-ex)+s*(p[1]-ey),-s*(p[0]-ex)+c*(p[1]-ey)] for p in z] for r,z in polys.items()}
    candidates={}
    for p in paths:
        pos,y,_,v,a,_=point;points=[]
        for k in range(H):
            j=p[k//10][0];dt=.1;pos+=v*dt+.5*a*dt**2+j*dt**3/6;v+=a*dt+.5*j*dt**2;a+=j*dt;xx,yy=world(pos,y);points.append((xx,yy,(k+1)*dt))
        candidates[p]=local_candidate(points,meta,x['dt'])
    score,work=cycle.score(x,candidates,region,improved=improved,deadline=deadline,**({} if resource_history is None else dict(resource_history=resource_history,actor_ids=meta['actor_ids'])),**({} if forecast is None else dict(forecast=forecast,stale_extra=stale_extra)));return score,work,meta


def plan_prefix(frames,maps,polys,cycle=None,*,horizon=9):
    from rampd_core.multistage_resource_planner import search
    task,initial,paths,world,receipt=construct(frames,maps,polys,horizon=horizon);modes={}
    for mode in (('fixed','base','feedback') if cycle is not None else ('fixed',)):
        start=time.perf_counter();kw={};work={};score_receipt={};scores=None
        if mode!='fixed':
            scores,work,score_receipt=predict_score(cycle,frames,maps,polys,initial,paths,world,mode=='feedback');kw['selector']=lambda rem,seen:max(rem,key=lambda cell:scores[cell[1]]['score'])
        r=search(task,initial,tuple(task['worlds']),0,paths,first=True,**kw)
        modes[mode]=dict(result=r,work=work,model_receipt=score_receipt,total_s=time.perf_counter()-start)
    return dict(scope='ACTUAL_LOG_PREFIX_DECLARED_SHADOW_NO_CONTROL_AUTHORITY',task=task,initial=initial,paths=paths,measurement=receipt,modes=modes,formal_sc=False,online_allowed=False)


def run(a):
    p=a.source/'state_logs.json';s=json.loads((a.source/'summary.json').read_text());d=json.loads(p.read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['mode']!='ORACLE_STATE_BASELINE':raise ValueError('receipt')
    cycle=None;identity=None
    if a.persistent_run or a.feedback_run:
        if not a.persistent_run or not a.feedback_run:raise ValueError('both checkpoints required')
        import torch
        from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
        from probe_prediction_resource_planner import load_models
        torch.set_num_threads(1);b,p,f,identity,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);cycle=ResourcePredictionCycle(b,p,f,draws=a.draws,groups=groups)
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for ep in d['episodes']:
        k={'drive':25,'brake_restart':25,'slow':30}[ep['arm']];frames=ep['frames'][k-10:k+1]
        try:r=plan_prefix(frames,d['map_segments'],d['resource_polygons'],cycle)
        except ValueError as e:r=dict(scope='UNRESOLVED_SHADOW_INPUT',reason=str(e),modes={})
        rows.append(dict(arm=ep['arm'],anchor=k,cutoff=frames[-1]['time_s'],**r))
    (a.output/'rows.json').write_text(json.dumps(rows,allow_nan=False));summary=dict(scope='ACTUAL_CARLA_ORACLE_PREFIX_DECLARED_CONTINUOUS_SHADOW',weights=identity,queries=len(rows),modes={m:dict(certified=sum(r['modes'][m]['result']['completion_certified'] for r in rows if m in r['modes']),queries=sum(m in r['modes'] for r in rows),mean_total_s=sum(r['modes'][m]['total_s'] for r in rows if m in r['modes'])/max(1,sum(m in r['modes'] for r in rows))) for m in ('fixed','base','feedback') if any(m in r['modes'] for r in rows)},rejected=[dict(arm=r['arm'],reason=r['reason']) for r in rows if 'reason'in r],formal_sc=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--factual-run',type=Path);p.add_argument('--draws',type=int,default=8);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
