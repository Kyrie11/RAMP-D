#!/usr/bin/env python3
"""Dynamic declared-box root ranking; optional bound neural checkpoints.
Same public prefix, complete hard support, finite bank and budget per method.
No realized future is supplied to the predictor. Not full REA or CARLA.
"""
import argparse,json,math,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,GEOM,digest
from rampd_core.multistage_resource_planner import search,ResourceExecution
from rampd_core.learning.multistage_search_value import budget_selector,minimum_prefix_bundle
from probe_multistage_velocity_planner import task_and_bank
from probe_multistage_search_value import nominal_penalty
from replay_curved_execution import plant


def families():
    for name,y in [('start',3.3),('slow',3.8),('direction_change',3.5),('return',4.5)]:
        task,bank=task_and_bank()
        for w,z in task['worlds'].items():
            v=1. if int(w)<2 else 2.
            if name=='start': seg=[(0,.25,0,0),(.25,6,0,v)]
            elif name=='slow': seg=[(0,1,0,v),(1,6,0,.4*v)]
            elif name=='direction_change': seg=[(0,1,0,v),(1,6,.3,v)]
            else: seg=[(0,1,0,-.5),(1,2,0,v),(2,6,0,-.4)]
            z['obstacles']=[dict(obstacle=[[5.15,5.55],[y-1,y+1]],motion_segments=[dict(start=str(a),end=str(b),velocity=[[vx,vx],[vy,vy]]) for a,b,vx,vy in seg])]
        yield name,task,bank


def forecast(task,bank,cycle,mode,delay,deadline):
    import torch
    from rampd_core.learning.public_track_inputs import delivered_track_frames,build_estimated_anchor_inputs,estimated_anchor_extra,local_candidate
    from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
    from probe_prediction_resource_planner import nominal_centers
    from rampd_core.learning.rea_encoder import current_anchor
    from rampd_core.learning.task_world_selection import sampled_resource_events
    z=next(iter(task['worlds'].values()))['obstacles'][0]['obstacle'];ox,oy=[sum(v)/2 for v in z];l,w=[v[1]-v[0] for v in z];packets=[]
    for i in range(-25,1):
        t=i/10;a=dict(id='ego',category='vehicle',state=[2*t+GEOM.center_offset_x_m,GEOM.center_offset_y_m,0.,2.,0.,GEOM.length_m,GEOM.width_m]);b=dict(id='other',category='vehicle',state=[ox,oy,0.,0.,0.,l,w])
        for actor,d,channel in [(a,0.,'EGO_LOCALIZATION'),(b,delay,'DECLARED_VISIBILITY')]:packets.append(dict(source_time_s=t,received_time_s=t+d,actor=actor,channel=channel))
    reg=PublicTrackRegistry();reg.update(packets,0.);frames=delivered_track_frames(packets,0.,ego_id='ego',history_steps=26)
    maps=[dict(id='lane',kind='lane',start=[-6.,0.],end=[16.,0.],successors=0,predecessors=0)]
    x,m=build_estimated_anchor_inputs(frames,'ego',maps,reg.snapshot(),cutoff_time_s=0.,horizon=30,mode='DECLARED_HYPOTHESIS');extra=estimated_anchor_extra(frames,m,x);ex,ey=m['origin']
    polys={r['id']:[[a-ex,b-ey] for a,b in [(r['x'][0],task['road'][1][0]),(r['x'][1],task['road'][1][0]),(r['x'][1],task['road'][1][1]),(r['x'][0],task['road'][1][1])]] for r in next(iter(task['worlds'].values()))['resource_windows']}
    candidates={p:local_candidate(nominal_centers([sum(v)/2 for v in INITIAL],p,30),m,x['dt']) for p in bank}
    if mode=='cv' and cycle is None:
        a=current_anchor(x);scores={}
        for p,c in candidates.items():
            if time.perf_counter()>=deadline:break
            xy=(a[:,:,None,:2]+a[:,:,None,4:6]*x['dt'][:,None,:,None])[:,None].clone();xy[:,:,0]=c[:,None,:,:2];ev=sampled_resource_events(xy,x,polys,[0,1],heading_policy='velocity_proxy');bits=[any(ev[f'resource:{rid}:0']['sampled_occupancy'][0][j] and ev[f'resource:{rid}:1']['sampled_occupancy'][0][j] for rid in polys) for j in range(1,31)];prox=float(torch.exp(-(xy[:,:,1:]-c[:,None,None,:,:2]).norm(dim=-1).min()/3));scores[p]=dict(score=-sum(bits)/30-.25*any(bits)-.1*prox)
        work=dict(encoder_calls=0,candidates=len(scores))
    else:scores,work=cycle.score(x,candidates,polys,improved=mode=='feedback',deadline=deadline,forecast={'cv':'cv','anchor':'anchor','adapter':'adapter'}.get(mode),stale_extra=extra)
    return scores,work,m


def run(out,limit,budget,max_checks,cycle=None,weights=None,delay=1.5,closed_loop=False):
    out.mkdir(parents=True,exist_ok=False);rows=[];modes=['fixed','cheap','cv','cv_delayed']+(['base','feedback','anchor_delayed']+(['adapter_delayed'] if cycle.stale_adapter is not None else []) if cycle is not None else [])
    for name,task,bank in list(families())[:limit]:
        ws=tuple(task['worlds']);ref=search(task,INITIAL,ws,0,bank,first=False);table={(r['world'],r['path']):r['status'] for r in ref['records']};rec=dict(family=name,task=task,bank=bank,task_digest=digest(task),reference_records=ref['records'],reference_certified=ref['completion_certified'],teacher=minimum_prefix_bundle(task,ws,table),modes={},training_allowed=False,formal_sc=False)
        for mode in modes:
            start=time.perf_counter();deadline=start+budget;work={};meta={};scores={};selector=None
            if mode not in ('fixed','cheap'):scores,work,meta=forecast(task,bank,cycle,mode.removesuffix('_delayed'),delay if mode.endswith('_delayed') else 0.,deadline)
            if mode!='fixed':
                penalties={(w,p):nominal_penalty(task,w,p)+(max(0.,-scores[p]['score']) if p in scores else 0.) for w in ws for p in bank};selector=budget_selector(task,ws,penalties)
            r=search(task,INITIAL,ws,0,bank,first=True,max_checks=max_checks,soft_seconds=max(0.,deadline-time.perf_counter()),selector=selector);total=time.perf_counter()-start
            rec['modes'][mode]=dict(certified=r['completion_certified'] and total<=budget,late_result=bool(r['completion_certified'] and total>budget),checks=r['checks'],integrations=r['integrations'],elapsed_s=total,scoring=work,actor_ids=meta.get('actor_ids',[]),estimated=meta.get('estimated_actor_ids',[]),scores=[dict(path=p,**s) for p,s in scores.items()],first_action=None if not r['policy'] else next(iter(r['policy'].values()))['path'][0])
        if closed_loop and ref['completion_certified']:
            rec['managed_execution']=[]
            for truth in ws:
                e=ResourceExecution(task,INITIAL,[sum(v)/2 for v in INITIAL],require_commit=True);trace=[]
                for k in range(task['horizon']):
                    r=e.plan([p[k:] for p in bank],prefer_inherited=True);assert r['completion_certified'];commit=e.commit_pending(expected_context=e.identity,expected_offset=k);point,_=plant(e.point,commit['control'],(0.,0.),r['certificate']);post=e.observe(k+1,point,task['worlds'][truth]['observations'][k],commit=commit);trace.append(dict(checks=r['checks'],integrations=r['integrations'],status=r['status'],commit=commit,post=post))
                rec['managed_execution'].append(dict(world=truth,completed=trace[-1]['post']['task_completed'],trace=trace))
        rows.append(rec);(out/'families.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,ref['completion_certified'],{m:(r['certified'],r['checks']) for m,r in rec['modes'].items()},flush=True)
    summary=dict(scope='DECLARED_DYNAMIC_BOX_ROOT_RANKING_NOT_FULL_REA_OR_PHYSICAL_CLOSED_LOOP',families=len(rows),weights=weights,budget_s=budget,max_checks=max_checks,reference_certified=sum(r['reference_certified'] for r in rows),modes={m:dict(certified=sum(r['modes'][m]['certified'] for r in rows),checks=sum(r['modes'][m]['checks'] for r in rows),integrations=sum(r['modes'][m]['integrations'] for r in rows),mean_s=sum(r['modes'][m]['elapsed_s'] for r in rows)/len(rows)) for m in modes},managed_completed=sum(z['completed'] for r in rows for z in r.get('managed_execution',[])),training_allowed=False,formal_sc=False,online_allowed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=4);p.add_argument('--budget',type=float,default=10.);p.add_argument('--max-checks',type=int,default=12);p.add_argument('--closed-loop',action='store_true');p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--factual-run',type=Path);p.add_argument('--stale-adapter-run',type=Path);a=p.parse_args();cycle=weights=None
    if a.persistent_run or a.feedback_run or a.factual_run:
        if not all((a.persistent_run,a.feedback_run,a.factual_run)):raise ValueError('all bound checkpoints required')
        import torch
        from probe_prediction_resource_planner import load_models
        from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
        torch.set_num_threads(1);b,pm,f,weights,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);adapter=None
        if a.stale_adapter_run:
            from rampd_core.learning.stale_residual_adapter import StaleResidualAdapter
            ar=json.loads((a.stale_adapter_run/'summary.json').read_text());ap=a.stale_adapter_run/'adapter.pt';h=hashlib.sha256(ap.read_bytes()).hexdigest()
            if h!=ar['adapter_sha256'] or ar['base_sha256']!=weights['base_binding']:raise ValueError('adapter binding')
            adapter=StaleResidualAdapter(b);adapter.correction.load_state_dict(torch.load(ap,map_location='cpu',weights_only=True));adapter.eval();weights['stale_adapter']=h
        cycle=ResourcePredictionCycle(b,pm,f,groups=groups,stale_adapter=adapter)
    if a.limit<1 or not math.isfinite(a.budget) or a.budget<=0 or a.max_checks<0:raise ValueError('budget/limit')
    print(run(a.output,a.limit,a.budget,a.max_checks,cycle,weights,closed_loop=a.closed_loop))
