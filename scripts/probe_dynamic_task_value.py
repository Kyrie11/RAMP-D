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
from rampd_core.learning.finite_discovery_audit import DeferredSelector
from probe_multistage_velocity_planner import task_and_bank
from probe_multistage_search_value import nominal_penalty
from replay_curved_execution import plant


def families(prefix_v2=False):
    for name,y in [('start',3.3),('slow',3.8),('direction_change',3.5),('return',4.5)]:
        task,bank=task_and_bank()
        for w,z in task['worlds'].items():
            v=1. if int(w)<2 else 2.
            if prefix_v2 and name=='slow':seg=[(0,1,0,1.),(1,6,0,.4*v)]
            elif prefix_v2 and name=='direction_change':seg=[(0,1,0,1.),(1,6,.3,v)]
            elif name=='start': seg=[(0,.25,0,0),(.25,6,0,v)]
            elif name=='slow': seg=[(0,1,0,v),(1,6,0,.4*v)]
            elif name=='direction_change': seg=[(0,1,0,v),(1,6,.3,v)]
            else: seg=[(0,1,0,-.5),(1,2,0,v),(2,6,0,-.4)]
            z['obstacles']=[dict(obstacle=[[5.15,5.55],[y-1,y+1]],motion_segments=[dict(start=str(a),end=str(b),velocity=[[vx,vx],[vy,vy]]) for a,b,vx,vy in seg])]
        yield name,task,bank


def forecast(task,bank,cycle,mode,delay,deadline,*,prefix_v2=False,return_history=False,history_on=False,history_timing=False,forecast_knots=30):
    if type(forecast_knots) is not int or forecast_knots not in (30,60):raise ValueError("matched forecast horizon")
    import torch
    from rampd_core.learning.public_track_inputs import delivered_track_frames,build_estimated_anchor_inputs,estimated_anchor_extra,local_candidate
    from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
    from probe_prediction_resource_planner import nominal_centers
    from rampd_core.learning.rea_encoder import current_anchor
    from rampd_core.learning.task_world_selection import sampled_resource_events
    worlds=list(task['worlds'].values())
    if not worlds or any(len(w['obstacles'])!=1 for w in worlds):raise ValueError('dynamic forecast requires exactly one declared obstacle per world')
    z=worlds[0]['obstacles'][0]['obstacle']
    if any(w['obstacles'][0]['obstacle']!=z for w in worlds):raise ValueError('no shared public root footprint; cannot use first hidden world as observation')
    geom=lambda w:{r['id']:r['x'] for r in w['resource_windows']}
    if any(geom(w)!=geom(worlds[0]) for w in worlds):raise ValueError('dynamic forecast requires common resource geometry')
    ox,oy=[sum(v)/2 for v in z];l,w=[v[1]-v[0] for v in z];packets=[]
    # V2 worlds have a shared public root velocity; no realized future.
    vx=vy=0.;yaw=0.
    if prefix_v2:
        velocities={tuple(tuple(x) for x in z['obstacles'][0]['motion_segments'][0]['velocity']) for z in task['worlds'].values()}
        if len(velocities)!=1:raise ValueError('v2 common initial velocity required')
        vv=next(iter(velocities));vx,vy=(v[0] for v in vv)
        if any(v[0]!=v[1] for v in vv):raise ValueError('v2 deterministic public prefix')
        yaw=math.pi/2;l,w=w,l
    if return_history and (not prefix_v2 or (vx,vy)!=(0.,-.5)):raise ValueError('return history requires declared V2 returning prefix')
    if history_on and not return_history:raise ValueError('paired return history only')
    for i in range(-25,1):
        t=i/10;a=dict(id='ego',category='vehicle',state=[2*t+GEOM.center_offset_x_m,GEOM.center_offset_y_m,0.,2.,0.,GEOM.length_m,GEOM.width_m]);by=oy+vy*t;bv=vy
        if return_history and t<-.5:by=oy+.25+1.125*(t+.5);bv=1.125
        b=dict(id='other',category='vehicle',state=[ox+vx*t,by,yaw,vx,bv,l,w])
        for actor,d,channel in [(a,0.,'EGO_LOCALIZATION'),(b,delay,'DECLARED_VISIBILITY')]:packets.append(dict(source_time_s=t,received_time_s=t+d,actor=actor,channel=channel))
    reg=PublicTrackRegistry();reg.update(packets,0.);frames=delivered_track_frames(packets,0.,ego_id='ego',history_steps=26)
    maps=[dict(id='lane',kind='lane',start=[-6.,0.],end=[16.,0.],successors=0,predecessors=0)]
    x,m=build_estimated_anchor_inputs(frames,'ego',maps,reg.snapshot(),cutoff_time_s=0.,horizon=forecast_knots,mode='DECLARED_HYPOTHESIS');extra=estimated_anchor_extra(frames,m,x);ex,ey=m['origin']
    polys={r['id']:[[a-ex,b-ey] for a,b in [(r['x'][0],task['road'][1][0]),(r['x'][1],task['road'][1][0]),(r['x'][1],task['road'][1][1]),(r['x'][0],task['road'][1][1])]] for r in next(iter(task['worlds'].values()))['resource_windows']}
    history=None
    if history_on:
        from probe_integrated_state_cycle import sampled_contacts
        from rampd_core.learning.rolling_resource_history import PublicSampledResourceRegistry
        global_polys={r:[(a+ex,b+ey) for a,b in pts] for r,pts in polys.items()}
        memory=PublicSampledResourceRegistry('return_root',('ego','other'),polys)
        for tick,i in enumerate(range(-25,1)):
            # At root only already delivered measurements are available. No future data.
            memory.advance(tick,sampled_contacts(packets,i/10,global_polys,('ego','other'),delivery_cutoff=0.))
        history=memory.snapshot()
    candidates={p:local_candidate(nominal_centers([sum(v)/2 for v in INITIAL],p,forecast_knots),m,x['dt']) for p in bank}
    if mode=='cv' and cycle is None:
        a=current_anchor(x);scores={}
        for p,c in candidates.items():
            if time.perf_counter()>=deadline:break
            xy=(a[:,:,None,:2]+a[:,:,None,4:6]*x['dt'][:,None,:,None])[:,None].clone();xy[:,:,0]=c[:,None,:,:2];ev=sampled_resource_events(xy,x,polys,[0,1],heading_policy='velocity_proxy');bits=[any(ev[f'resource:{rid}:0']['sampled_occupancy'][0][j] and ev[f'resource:{rid}:1']['sampled_occupancy'][0][j] for rid in polys) for j in range(1,forecast_knots+1)];prox=float(torch.exp(-(xy[:,:,1:]-c[:,None,None,:,:2]).norm(dim=-1).min()/3));
            reentry=0.;overlap=[False]*forecast_knots
            if history is not None:
                from rampd_core.learning.rolling_resource_history import sampled_reentry_overlap_bits
                for row in history['rows']:
                    _,aid,rid=row['key']
                    if aid!='other':continue
                    eb=ev[f'resource:{rid}:0']['sampled_occupancy'][0][1:];fb=ev[f'resource:{rid}:1']['sampled_occupancy'][0][1:]
                    bits2=sampled_reentry_overlap_bits(row['joint_states'],fb,eb);overlap=[a or b for a,b in zip(overlap,bits2)]
                reentry=float(any(overlap))
            scores[p]=dict(score=-sum(bits)/forecast_knots-.25*any(bits)-.1*prox-.25*(sum(overlap)/forecast_knots if history_timing else reentry),cooccupancy_fraction=sum(bits)/forecast_knots,any_cooccupancy=float(any(bits)),proximity=prox,reentry_overlap_upper=reentry,reentry_overlap_fraction_upper=sum(overlap)/forecast_knots,history_timing=history_timing,history_used=history is not None,other_occupancy_by_resource={rid:[float(v) for v in ev[f'resource:{rid}:1']['sampled_occupancy'][0][1:]] for rid in polys},forecast_times_s=x['dt'][0].tolist())
        work=dict(encoder_calls=0,candidates=len(scores))
    else:scores,work=cycle.score(x,candidates,polys,improved=mode=='feedback',deadline=deadline,forecast={'cv':'cv','anchor':'anchor','adapter':'adapter','persistent_pre':'persistent_pre','response_direct':'direct_response'}.get(mode),stale_extra=extra,resource_history=history,actor_ids=m['actor_ids'] if history is not None else None,history_timing=history_timing)
    if history is not None:work['resource_history']=history
    return scores,work,m


def run(out,limit,budget,max_checks,cycle=None,weights=None,delay=1.5,closed_loop=False,prefix_v2=False,gated=False,cheap_checks=4,family_names=None,managed_budget=None,stop_impossible=False):
    out.mkdir(parents=True,exist_ok=False);rows=[];modes=['fixed','cheap','cv','cv_delayed']+(['base','feedback','anchor_delayed']+(['adapter_delayed'] if cycle.stale_adapter is not None else []) if cycle is not None else [])
    if prefix_v2 and cycle is not None:modes.insert(modes.index('feedback'),'persistent_pre')
    if gated:modes+=['gated_cv']+(['gated_base','gated_feedback'] if cycle is not None else [])
    for name,task,bank in [r for r in families(prefix_v2) if family_names is None or r[0] in family_names][:limit]:
        ws=tuple(task['worlds']);ref=search(task,INITIAL,ws,0,bank,first=False);table={(r['world'],r['path']):r['status'] for r in ref['records']};rec=dict(family=name,task=task,bank=bank,task_digest=digest(task),reference_records=ref['records'],reference_certified=ref['completion_certified'],teacher=minimum_prefix_bundle(task,ws,table),modes={},training_allowed=False,formal_sc=False)
        for mode in modes:
            start=time.perf_counter();deadline=start+budget;work={};meta={};scores={};selector=None
            cheap={(w,p):nominal_penalty(task,w,p) for w in ws for p in bank} if mode!='fixed' else {}
            def predict(remaining=None,observed=None):
                nonlocal scores,work,meta
                forecast_mode=mode.removeprefix('gated_').removesuffix('_delayed')
                if time.perf_counter()>=deadline:return {}
                chosen=bank if remaining is None else list(dict.fromkeys(p for w,p in remaining))
                scores,work,meta=forecast(task,chosen,cycle,forecast_mode,delay if mode.endswith('_delayed') else 0.,deadline,prefix_v2=prefix_v2)
                return {(w,p):max(0.,-scores[p]['score']) for w in ws for p in chosen if p in scores}
            if mode.startswith('gated_'):
                selector=DeferredSelector(task,ws,cheap,predict,cheap_checks=cheap_checks)
            elif mode!='fixed':
                extra={} if mode=='cheap' else predict()
                selector=budget_selector(task,ws,{c:v+extra.get(c,0.) for c,v in cheap.items()})
            r=search(task,INITIAL,ws,0,bank,first=True,max_checks=max_checks,soft_seconds=max(0.,deadline-time.perf_counter()),selector=selector,stop_when_no_bundle=stop_impossible);total=time.perf_counter()-start
            if mode.startswith('gated_'):work=dict(work,gate_triggered=selector.triggered,cheap_checks=cheap_checks)
            rec['modes'][mode]=dict(certified=r['completion_certified'] and total<=budget,late_result=bool(r['completion_certified'] and total>budget),checks=r['checks'],integrations=r['integrations'],elapsed_s=total,scoring=work,actor_ids=meta.get('actor_ids',[]),estimated=meta.get('estimated_actor_ids',[]),scores=[dict(path=p,**s) for p,s in scores.items()],verification_order=[dict(world=q['world'],path=q['path'],status=q['status']) for q in r['records']],timing=r.get('timing_breakdown'),finite_stop_reason=r.get('finite_stop_reason'),first_action=None if not r['policy'] else next(iter(r['policy'].values()))['path'][0])
        if closed_loop and ref['completion_certified']:
            rec['managed_execution']=[]
            for truth in ws:
                e=ResourceExecution(task,INITIAL,[sum(v)/2 for v in INITIAL],require_commit=True);trace=[]
                for k in range(task['horizon']):
                    paths=[p[k:] for p in bank]
                    if managed_budget is None:
                        r=e.plan(paths,prefer_inherited=True);commit=e.commit_pending(expected_context=e.identity,expected_offset=k) if r['completion_certified'] else None
                    else:
                        r=e.managed_cycle(paths,soft_seconds=managed_budget,refinement_seconds=0.,max_checks=max_checks);commit=r['commit']
                    if commit is None:
                        trace.append(dict(checks=r['checks'],integrations=r['integrations'],status=r['status'],commit=None,post=None));break
                    point,_=plant(e.point,commit['control'],(0.,0.),r['certificate']);post=e.observe(k+1,point,task['worlds'][truth]['observations'][k],commit=commit);trace.append(dict(checks=r['checks'],integrations=r['integrations'],status=r['status'],commit=commit,post=post))
                rec['managed_execution'].append(dict(world=truth,completed=bool(trace[-1]['post'] and trace[-1]['post']['task_completed']),trace=trace))
        rows.append(rec);(out/'families.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,ref['completion_certified'],{m:(r['certified'],r['checks']) for m,r in rec['modes'].items()},flush=True)
    summary=dict(scope='DECLARED_DYNAMIC_BOX_ROOT_RANKING_NOT_FULL_REA_OR_PHYSICAL_CLOSED_LOOP',families=len(rows),weights=weights,prefix_v2=prefix_v2,gated=gated,stop_impossible=stop_impossible,cheap_checks=cheap_checks,prediction_horizon_s=3.,task_horizon_s=6.,budget_s=budget,max_checks=max_checks,reference_certified=sum(r['reference_certified'] for r in rows),modes={m:dict(certified=sum(r['modes'][m]['certified'] for r in rows),checks=sum(r['modes'][m]['checks'] for r in rows),integrations=sum(r['modes'][m]['integrations'] for r in rows),mean_s=sum(r['modes'][m]['elapsed_s'] for r in rows)/len(rows)) for m in modes},managed_budget=managed_budget,managed_completed=sum(z['completed'] for r in rows for z in r.get('managed_execution',[])),training_allowed=False,formal_sc=False,online_allowed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=4);p.add_argument('--budget',type=float,default=10.);p.add_argument('--max-checks',type=int,default=12);p.add_argument('--closed-loop',action='store_true');p.add_argument('--prefix-v2',action='store_true');p.add_argument('--families',nargs='+',choices=['start','slow','direction_change','return']);p.add_argument('--managed-budget',type=float);p.add_argument('--gated',action='store_true');p.add_argument('--stop-impossible',action='store_true');p.add_argument('--cheap-checks',type=int,default=4);p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--factual-run',type=Path);p.add_argument('--stale-adapter-run',type=Path);a=p.parse_args();cycle=weights=None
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
    if a.limit<1 or not math.isfinite(a.budget) or a.budget<=0 or a.max_checks<0 or a.cheap_checks<0 or (a.managed_budget is not None and (not math.isfinite(a.managed_budget) or a.managed_budget<0)):raise ValueError('budget/limit')
    print(run(a.output,a.limit,a.budget,a.max_checks,cycle,weights,closed_loop=a.closed_loop,prefix_v2=a.prefix_v2,gated=a.gated,cheap_checks=a.cheap_checks,family_names=a.families,managed_budget=a.managed_budget,stop_impossible=a.stop_impossible))
