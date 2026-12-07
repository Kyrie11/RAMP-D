#!/usr/bin/env python3
"""Isolated CARLA 0.9.16 experimental planner/actuator connection.
This is NOT a safety-certified CARLA controller. The existing Native model
is a declared straight proxy; the actual actuator map is not calibrated.
Default is shadow only. Experimental mode tracks a reference with bounded
throttle/brake, records conformance, and stops at first measured discrepancy.
No certificate authorizes a real vehicle or an unisolated simulation.
"""
import argparse,fcntl,hashlib,json,math,sys,time
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.carla_map_identity import require_map
from rampd_core.multistage_resource_planner import search,ResourceExecution
from rampd_core.curved_branch_reference import box
from rampd_core.learning.public_track_inputs import build_track_inputs
from a60_carla_actor_trials import survey_sites,world_provenance
from probe_logged_state_planner import construct,predict_score
from straight_shadow_anchor import warmup_config,warmup_decision,anchor_diagnostics
from actuator_readiness import drive_initialization,forward_gear_ready,warmup_readback
from rampd_core.learning.multistage_search_value import budget_selector
from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
from probe_prediction_resource_planner import load_models


def plan_scored_cycle(eng,bank,frames,maps,polygons,world_coordinates,cycle,mode,soft_seconds,max_scored_paths,*,input_mode="ORACLE_STATE_BASELINE",prefer_inherited=False,registry_tracks=None,resource_history=None):
    """Shared live/numeric shadow pipeline; no change to independent support."""
    if resource_history is not None and resource_history['context_id']!=eng.identity:raise ValueError('resource history task binding')
    begin=time.perf_counter();deadline=begin+soft_seconds;k=eng.offset;paths=list(dict.fromkeys(p[k:] for p in bank));work={};selector=None
    if prefer_inherited and eng.has_inherited:
        # Only for the existing fixed declared task. No new support/physics
        # authorization; eng.plan rechecks exact task/history/state binding.
        r=eng.plan([],prefer_inherited=True);total=time.perf_counter()-begin
        return r,dict(prediction_work={'skipped':'BOUND_PRIOR_SUFFIX'},scoring_s=0.,total_s=total,cycle_budget_s=soft_seconds,cycle_budget_overrun=total>soft_seconds,public_actor_ids=[],support=list(eng.support),inheritance_only=True)
    # A fixed search (or expired budget) does not need a neural feature tensor.
    meta={'actor_ids':[]};forecast=mode if mode in ('cv','anchor','adapter') else None;extra=None
    if cycle is not None and soft_seconds>0 and paths and time.perf_counter()<deadline:
        if forecast is None:X,meta=build_track_inputs(frames,'target',maps,horizon=min(30,10*len(paths[0])),mode=input_mode,cutoff_time_s=frames[-1]['time_s'])
        else:
            from rampd_core.learning.public_track_inputs import build_estimated_anchor_inputs,estimated_anchor_extra
            if registry_tracks is None:raise ValueError('public registry required for stale forecast')
            X,meta=build_estimated_anchor_inputs(frames,'target',maps,registry_tracks,horizon=min(30,10*len(paths[0])),mode=input_mode,cutoff_time_s=frames[-1]['time_s'])
            extra=estimated_anchor_extra(frames,meta,X)
    if cycle is not None and len(meta['actor_ids'])>1 and time.perf_counter()<deadline:
        scored=paths[:max_scored_paths];scores,work,_=predict_score(cycle,frames,maps,polygons,eng.initial,scored,world_coordinates,mode=='feedback',input_mode=input_mode,point=eng.point,prepared=(X,meta),deadline=deadline,forecast=forecast,stale_extra=extra,resource_history=resource_history);work['scores']=[dict(path=p,**s) for p,s in scores.items()];penalties={(w,p):max(0.,-scores[p]['score']) if p in scores else 1. for w in eng.support for p in paths}
        for p in eng.inherited_paths():
            for v in eng.support:penalties.setdefault((v,p),1.)
        selector=budget_selector(eng.task,eng.support,penalties,k) if scores else None
    elif cycle is not None:work={'skipped':'NO_CURRENT_OTHER_OR_BUDGET'}
    spent=time.perf_counter()-begin;r=eng.plan(paths,first=True,soft_seconds=max(0.,deadline-time.perf_counter()),selector=selector)
    total=time.perf_counter()-begin
    return r,dict(prediction_work=work,scoring_s=spent,total_s=total,cycle_budget_s=soft_seconds,cycle_budget_overrun=total>soft_seconds,public_actor_ids=meta['actor_ids'],estimated_actor_ids=meta.get('estimated_actor_ids',[]),unrepresented_actor_ids=sorted(set(meta.get('unrepresented_registry_actor_ids',[]))|set(meta.get('unrepresented_current_actor_ids',[]))|set(meta.get('not_observed_in_current_frame',[]))-set(meta['actor_ids'])),forecast=forecast,support=list(eng.support))

def run(a):
    if a.max_scored_paths<1 or a.draws<1 or not math.isfinite(a.soft_seconds) or a.soft_seconds<0:raise ValueError('compute budget')
    if a.experimental_actuator and a.experimental_ackermann:raise ValueError('choose one experimental controller')
    if a.ackermann_prime_drive and not (a.ackermann_warmup and a.experimental_ackermann):raise ValueError('drive priming requires Ackermann warmup')
    if a.prefer_inherited and a.predict_mode!='fixed':raise ValueError('inheritance-only pilot is fixed declared support')
    if a.calibration_profile and (not a.experimental_ackermann or not a.ackermann_warmup or not a.warmup_settle or a.predict_mode!='fixed'):raise ValueError('calibration requires isolated stable Ackermann warmup')
    if a.ackermann_warmup and not a.experimental_ackermann:raise ValueError('warmup requires experimental Ackermann mode')
    if not math.isfinite(a.ackermann_accel_limit) or not .1<=a.ackermann_accel_limit<=2.:raise ValueError('experimental setpoint limit')
    if not a.confirm_isolated_world or not a.confirm_exclusive_tick:raise ValueError('isolated exclusive simulation required')
    if (a.experimental_actuator or a.experimental_ackermann) and a.predict_mode!='fixed':raise ValueError('learned live mode is shadow only until actuator calibration')
    warm_config=warmup_config(settle=a.warmup_settle,max_ticks=a.warmup_max_ticks,spawn_distance=a.warmup_spawn_distance,target_speed=a.warmup_target_speed)
    import carla
    client=carla.Client(a.host,a.port);client.set_timeout(20.);world=client.get_world();require_map(world.get_map().name,a.expected_map)
    original=world.get_settings()
    if not client.get_server_version().startswith('0.9.16') or original.synchronous_mode or any(z.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for z in world.get_actors()):raise ValueError('empty asynchronous 0.9.16 world required')
    pose,site=survey_sites(world,carla,exhaustive=False,require_start_identity=True)
    if pose is None:raise RuntimeError('no straight site')
    wp=world.get_map().get_waypoint(pose.location);qs=wp.next(warm_config['spawn_distance_m'])
    if len(qs)!=1 or qs[0].is_junction or qs[0].road_id!=wp.road_id or qs[0].lane_id!=wp.lane_id:raise ValueError('straight site')
    a.output.mkdir(parents=True,exist_ok=False);source=world_provenance(world);actors=[];frames=[];snapshots=[];plans=[];trial=[];cleanup=[];status='INCOMPLETE';eng=None;warmup=[];failure=None;drive_init=None;controller_settings=None;calibration=[]
    o=[float(wp.transform.location.x),-float(wp.transform.location.y)];h=-math.radians(wp.transform.rotation.yaw);c,s=math.cos(h),math.sin(h)
    def xy(p):return [float(p.x),-float(p.y)]
    def point(x,y):return [o[0]+c*x-s*y,o[1]+s*x+c*y]
    def local(x,y):return [(x-o[0])*c+(y-o[1])*s,-(x-o[0])*s+(y-o[1])*c]
    maps=[dict(id='lane',kind='lane',start=point(0,0),end=point(80,0),successors=0,predecessors=0),*[dict(id=f'edge{i}',kind='road_edge',start=point(0,y),end=point(80,y),successors=0,predecessors=0) for i,y in enumerate((-1.8,1.8))]]
    polygons={r:[point(x,y) for x,y in [(lo,-1.8),(hi,-1.8),(hi,1.8),(lo,1.8)]] for r,lo,hi in [('r1',24.,27.),('r2',30.,34.)]}
    def spawn(p):
        obj=world.try_spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'),p)
        if obj is None:raise RuntimeError('spawn failed')
        actors.append(obj);return obj
    def measure(tick,command):
        sn=world.get_snapshot()
        if sn.frame!=tick:raise RuntimeError('foreign tick')
        tm=float(sn.timestamp.elapsed_seconds);rr=[];offline=[]
        for obj,ident in zip(actors,('ego','target')):
            state=sn.find(obj.id)
            if state is None:raise ValueError('missing snapshot actor')
            tr=state.get_transform();vel=state.get_velocity();acc=state.get_acceleration();ang=state.get_angular_velocity();bb=obj.bounding_box;pts=[xy(p) for p in bb.get_world_vertices(tr)];center=[sum(z[i] for z in pts)/len(pts) for i in range(2)];yaw=-math.radians(tr.rotation.yaw+bb.rotation.yaw)
            # Retain origin and raw velocities separately; origin velocity is
            # a center-velocity proxy, not calibrated rotating-box kinematics.
            rr.append(dict(id=ident,category='vehicle',state=center+[yaw,float(vel.x),-float(vel.y),2*float(bb.extent.x),2*float(bb.extent.y)]));offline.append(dict(id=ident,origin=xy(tr.location),projected_vertices=pts,acceleration_world=xy(acc),angular_velocity_raw=[float(ang.x),float(ang.y),float(ang.z)]))
        frames.append(dict(time_s=tm,actors=rr));snapshots.append(dict(frame=tick,time_s=tm,command=command,offline_geometry=offline))
    def readback():
        read=target.get_control();snapshots[-1]['control_readback']={k:getattr(read,k) for k in ('throttle','brake','steer','gear','reverse','hand_brake','manual_gear_shift')}
    def step(throttle,brake):
        target.apply_control(carla.VehicleControl(throttle=float(throttle),brake=float(brake),steer=0.));tick=world.tick();measure(tick,dict(throttle=throttle,brake=brake,steer=0.));readback()
    def prime_step(cmd):
        target.apply_control(carla.VehicleControl(**cmd));tick=world.tick();measure(tick,dict(drive_init=cmd));readback();return snapshots[-1]['control_readback']
    def ack_step(desired):
        # CARLA 0.9.16 acceleration is a symmetric internal PID limit, not signed acceleration.
        # Zero means fallback to simulator maximum, NOT zero acceleration. Jerk is not enforced by this controller.
        cmd=dict(speed=max(0.,float(desired)),acceleration=a.ackermann_accel_limit,jerk=0.,steer=0.,steer_speed=.1)
        target.apply_ackermann_control(carla.VehicleAckermannControl(**cmd));tick=world.tick();measure(tick,dict(ackermann=cmd));readback()
    ldx,ldy=[maps[0]['end'][i]-maps[0]['start'][i] for i in range(2)];ln=math.hypot(ldx,ldy);ux,uy=ldx/ln,ldy/ln
    def speed(f):
        z=next(z['state'] for z in f['actors'] if z['id']=='target');return ux*z[3]+uy*z[4]
    def projected():
        d=anchor_diagnostics(frames,maps,polygons);return [d['projected_x'],d['lateral_m'],0.,d['speed_mps'],d['acceleration_fd_mps2'],0.],d['yaw_rad']
    try:
        settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.1;settings.substepping=True;settings.max_substep_delta_time=.01;settings.max_substeps=10;world.apply_settings(settings)
        parked=spawn(pose);parked.set_simulate_physics(False);q=qs[0].transform;target=spawn(carla.Transform(carla.Location(x=q.location.x,y=q.location.y,z=q.location.z+.3),q.rotation))
        if a.experimental_ackermann:
            cfg=target.get_ackermann_controller_settings()
            controller_settings={k:float(getattr(cfg,k)) for k in ('speed_kp','speed_ki','speed_kd','accel_kp','accel_ki','accel_kd')}
        if a.ackermann_prime_drive:
            drive_init=drive_initialization(prime_step)
            drive_init.update(frames=list(frames),snapshots=list(snapshots));frames.clear();snapshots.clear()
            if drive_init['status']!='DRIVE_READY':
                status=drive_init['status'];failure=dict(stage='DRIVE_INIT',reason=status);return 3
        for _ in range(warm_config['max_ticks']):
            if a.ackermann_warmup:ack_step(warm_config['target_speed_mps'])
            else:step(.28,0.)
            verdict=warmup_decision(frames,maps,polygons,warm_config)
            warmup.append(dict(tick=len(frames),frame=snapshots[-1]['frame'],**verdict))
            if verdict['decision']!='CONTINUE':break
        if verdict['decision']!='READY':
            status=verdict['decision'];failure=dict(stage='WARMUP',reason=status,anchor=verdict['anchor']);print(json.dumps(failure,allow_nan=False));return 3
        if a.ackermann_prime_drive and not forward_gear_ready(snapshots[-1]['control_readback']):
            status='DRIVE_GEAR_LOST';failure=dict(stage='WARMUP',reason=status);return 3
        if a.calibration_profile:
            # Short empirical setpoint profiles before the declared first strip.
            # No planner execution, no inferred disturbance bound.
            from actuator_readiness import calibration_targets
            v0=speed(frames[-1]);targets=calibration_targets(v0,a.calibration_profile,ticks=a.calibration_ticks,rate=a.calibration_rate)
            for i,desired in enumerate(targets,1):
                before=anchor_diagnostics(frames,maps,polygons)
                if before['resource_headroom_m']<=.9 or not before['eligible']:
                    status='CALIBRATION_STOP_HEADROOM_OR_DOMAIN';break
                ack_step(desired);after=anchor_diagnostics(frames,maps,polygons)
                calibration.append(dict(sample=i,frame=snapshots[-1]['frame'],desired_speed=desired,before=before,after=after,readback=snapshots[-1]['control_readback'],physical_authorization=False))
                if not after['eligible'] or not forward_gear_ready(snapshots[-1]['control_readback']):
                    status='CALIBRATION_STOP_DOMAIN_OR_GEAR';break
            else:status='CALIBRATION_SAMPLES_RECORDED_NOT_BOUND'
            return 0 if status=='CALIBRATION_SAMPLES_RECORDED_NOT_BOUND' else 3
        task,initial,bank,world_coordinates,receipt=construct(frames[-11:],maps,polygons);pt,yaw=projected();eng=ResourceExecution(task,initial,[sum(v)/2 for v in initial])
        # State-level feature path is built from actual prefix, no future truth.
        X,meta=build_track_inputs(frames[-11:],'target',maps,mode='ORACLE_STATE_BASELINE',cutoff_time_s=frames[-1]['time_s']);start_clock=frames[-1]['time_s'];status='SHADOW_ONLY'
        cycle=None;weight_receipt=None
        if a.predict_mode!='fixed':
            if not a.persistent_run or not a.feedback_run:raise ValueError('both model checkpoints required')
            import torch
            torch.set_num_threads(1);b,pm,f,weight_receipt,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);cycle=ResourcePredictionCycle(b,pm,f,draws=a.draws,groups=groups)
        while eng.offset<task['horizon']:
            k=eng.offset;r,work=plan_scored_cycle(eng,bank,frames[-11:],maps,polygons,world_coordinates,cycle,a.predict_mode,a.soft_seconds,a.max_scored_paths,prefer_inherited=a.prefer_inherited)
            plans.append(dict(offset=k,result=r,declared_proxy_receipt=receipt,feature_receipt=meta,absolute_mission_start_s=start_clock,weights=weight_receipt,**work))
            if r['policy'] is None:status='NO_DECLARED_PLAN';break
            if not (a.experimental_actuator or a.experimental_ackermann):break
            cert=r['certificate'];u=r['control'];v0=eng.point[3];acc0=eng.point[4];bad=False
            for i in range(1,11):
                tm=i/10;desired=v0+acc0*tm+.5*u[0]*tm*tm;err=desired-speed(frames[-1]);throttle=min(.35,max(0.,.12+.25*err)) if err>=-.10 else 0.;brake=min(.35,max(0.,-.3*err)) if err<-.10 else 0.
                if a.experimental_ackermann:
                    # CARLA desired setpoints, NOT direct jerk/acceleration actuation.
                    ack_step(desired)
                else:step(throttle,brake)
                p,yaw=projected();t=Q(i,10);segments=[z for z in cert['segments'] if Q(*map(int,z['start_time_exact']))<=t<=Q(*map(int,z['end_time_exact']))];
                # This compares only the projected numerical model. It is not
                # an actual yaw/steering/acceleration measurement certificate.
                in_tube=bool(segments) and all(box(seg['tube']).contains(p) for seg in segments);clock_ok=abs(frames[-1]['time_s']-start_clock-(k+tm))<1e-5
                trial.append(dict(offset=k,sample=i,frame=snapshots[-1]['frame'],measurement_time_s=frames[-1]['time_s'],desired_speed=desired,reference_control=list(u),observed_projected=p,measured_yaw_residual=yaw,projected_inside_tube=in_tube,clock_ok=clock_ok,physical_authorization=False))
                if not in_tube or not clock_ok or abs(yaw)>.1:bad=True;status='PROJECTED_ACTUATOR_NONCONFORMANCE';break
            if bad:break
            try:eng.observe(k+1,p,'SILENCE')
            except ValueError:status='PROJECTED_ENDPOINT_NONCONFORMANCE';break
            X,meta=build_track_inputs(frames[-11:],'target',maps,mode='ORACLE_STATE_BASELINE',cutoff_time_s=frames[-1]['time_s']);status='PROJECTED_SAMPLES_CONFORMED_NOT_PHYSICAL_CERTIFICATE'
        if not plans:status='NO_PLAN'
        return 0 if status in ('SHADOW_ONLY','PROJECTED_SAMPLES_CONFORMED_NOT_PHYSICAL_CERTIFICATE') else 3
    except Exception as exc:
        status='ERROR';failure=dict(stage='PLANNER_OR_MEASUREMENT',type=type(exc).__name__,reason=str(exc));raise
    finally:
        for obj in reversed(actors):
            try:
                if not obj.destroy():cleanup.append('destroy returned false')
            except Exception as ex:cleanup.append(str(ex))
        try:world.apply_settings(original)
        except Exception as ex:cleanup.append(str(ex))
        rec=dict(scope='ISOLATED_CARLA_SHADOW_OR_UNCERTIFIED_ACTUATOR_CONFORMANCE',status=status,source=source,site=site,map_segments=maps,resource_polygons=polygons,warmup_config=warm_config,warmup=warmup,failure=failure,drive_init=drive_init,controller_settings=controller_settings,ackermann_warmup=a.ackermann_warmup,ackermann_internal_acceleration_limit=a.ackermann_accel_limit,frames=frames,snapshots=snapshots,plans=plans,trial=trial,calibration_profile=a.calibration_profile,calibration_config=dict(ticks=a.calibration_ticks,rate_mps2=a.calibration_rate) if a.calibration_profile else None,calibration=calibration,cleanup_errors=cleanup,formal_sc=False,physical_authorization=False,online_allowed=False,training_allowed=False);p=a.output/'trace.json';p.write_text(json.dumps(rec,allow_nan=False));(a.output/'summary.json').write_text(json.dumps(dict(status=status,failure=failure,warmup_ticks=len(warmup),warmup_final=warmup[-1] if warmup else None,drive_init_status=drive_init['status'] if drive_init else None,warmup_readback=warmup_readback(frames,snapshots,n=len(warmup)),frames=len(frames),plans=len(plans),actuator_samples=len(trial),calibration_samples=len(calibration),projected_failures=sum(not z['projected_inside_tube'] for z in trial),cleanup_errors=cleanup,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),physical_authorization=False),indent=2))
        if cleanup:raise SystemExit(4)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--expected-map',default='Town06_Opt');p.add_argument('--soft-seconds',type=float,default=5.);p.add_argument('--predict-mode',choices=('fixed','base','feedback'),default='fixed');p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--factual-run',type=Path);p.add_argument('--draws',type=int,default=8);p.add_argument('--max-scored-paths',type=int,default=2);p.add_argument('--experimental-actuator',action='store_true');p.add_argument('--experimental-ackermann',action='store_true');p.add_argument('--ackermann-warmup',action='store_true');p.add_argument('--ackermann-prime-drive',action='store_true',help='separate bounded brake-hold forward-gear initialization; no safety claim');p.add_argument('--warmup-settle',action='store_true',help='bounded stable-state admission; experimental only');p.add_argument('--warmup-max-ticks',type=int,default=80);p.add_argument('--warmup-spawn-distance',type=float,default=18.);p.add_argument('--ackermann-accel-limit',type=float,default=1.);p.add_argument('--prefer-inherited',action='store_true',help='reuse unchanged declared task suffix; not physical authorization');p.add_argument('--calibration-profile',choices=('hold','rise','fall','triangle','pulse'),help='short empirical pre-resource tracking profile; never a certificate');p.add_argument('--warmup-target-speed',type=float,default=2.5);p.add_argument('--calibration-ticks',type=int,default=4);p.add_argument('--calibration-rate',type=float,default=.25);p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with Path('/tmp/rampd_carla_a59_1_port_'+str(a.port)+'.lock').open('a+') as fd:
    fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);sys.exit(run(a))
