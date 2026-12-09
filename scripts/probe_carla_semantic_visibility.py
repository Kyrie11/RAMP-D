#!/usr/bin/env python3
"""Bounded static CARLA A/AA/B ray-hit teacher, NOT detector or free-space labels.
No planner controls or real-world calibration. Actor truth is offline only.
"""
import argparse,fcntl,json,queue,sys,time,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.carla_map_identity import require_map
from rampd_core.public_frame_contract import semantic_ray_hits,lidar_public_frame
from a60_carla_actor_trials import world_provenance
from dynamic_ray_site_contract import preflight,plan_json,bind_survey,pose_json,eligible_entry
from export_dynamic_ray_views import CAPTURE_CONTRACT,pose_close

def run(a):
    if not a.confirm_isolated_world or not a.confirm_exclusive_tick or not 2<=a.steps<=20:raise ValueError('exclusive idle world required')
    profile=getattr(a,'motion_profile','static');dynamic=profile!='static'
    if profile not in ('static','approach','depart') or dynamic and not a.paired_raw:raise ValueError('dynamic capture requires both raw channels')
    import carla
    client=carla.Client(a.host,a.port);client.set_timeout(20.);world=client.get_world();require_map(world.get_map().name,a.expected_map)
    if not client.get_server_version().startswith('0.9.16') or world.get_settings().synchronous_mode or any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('requires empty asynchronous CARLA 0.9.16')
    spawn_index=getattr(a,'spawn_index',None);blocker_offset=getattr(a,'blocker_offset_m',0.);blocker_distance=getattr(a,'blocker_distance_m',9.)
    if not math.isfinite(blocker_offset) or not math.isfinite(blocker_distance) or abs(blocker_offset)>2.5 or not 7<=blocker_distance<=11:raise ValueError('bounded scripted blocker geometry')
    if not dynamic and (blocker_offset!=0 or blocker_distance!=9):raise ValueError('new blocker geometry requires dynamic capture')
    survey_path=getattr(a,'site_survey',None)
    if survey_path is not None:
        if not dynamic or spawn_index is None:raise ValueError('--site-survey requires dynamic profile and explicit --spawn-index')
        eligible_entry(json.loads(Path(survey_path).read_text()),spawn_index)
    pose,site,distances,positions=preflight(world,carla,spawn_index,profile,a.steps,blocker_distance,blocker_offset)
    source=world_provenance(world)
    binding=bind_survey(survey_path,world,source,spawn_index,site,profile,a.steps,blocker_distance,blocker_offset,plan_json(pose,positions)) if survey_path else None
    if binding:
        binding['server_version']=client.get_server_version()
        if binding['server_version']!=json.loads(Path(survey_path).read_text())['server_version']:raise ValueError('survey/capture server version mismatch')
    a.output.mkdir(parents=True,exist_ok=False);original=world.get_settings();actors=[];sensor=None;raw_sensor=None;cleanup=[];rows=[];status='INCOMPLETE'
    def bbox_json(actor):
        b=actor.bounding_box;return dict(center_xyz=[b.location.x,b.location.y,b.location.z],extent_xyz=[b.extent.x,b.extent.y,b.extent.z],rotation_deg=[b.rotation.pitch,b.rotation.yaw,b.rotation.roll])
    def spawn(bp,p):
        x=world.try_spawn_actor(world.get_blueprint_library().find(bp),p)
        if x is None:raise RuntimeError('spawn failed '+bp)
        actors.append(x);x.set_simulate_physics(False);return x
    q=queue.Queue();buf={};raw_q=queue.Queue();raw_buf={}
    def take(queue_,buffer,tick):
        item=buffer.pop(tick,None);until=time.monotonic()+3
        while item is None and time.monotonic()<until:
            try:x=queue_.get(timeout=max(.001,until-time.monotonic()))
            except queue.Empty:break
            if x[0]<tick:continue
            if x[0]>tick:buffer[x[0]]=x;continue
            item=x
        return item if item is not None else (None,None,None,None)
    try:
        settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;world.apply_settings(settings)
        ego=spawn('vehicle.tesla.model3',pose);target=spawn('vehicle.tesla.model3',positions[1]);bp=world.get_blueprint_library().find('sensor.lidar.ray_cast_semantic')
        for key,value in dict(sensor_tick='0.0',rotation_frequency='20',channels='32',range='40',points_per_second='64000').items():bp.set_attribute(key,value)
        sensor=world.spawn_actor(bp,carla.Transform(carla.Location(z=2.2)),attach_to=ego);actors.append(sensor)
        sensor.listen(lambda m:q.put((int(m.frame),float(m.timestamp),bytes(m.raw_data),pose_json(m.transform))))
        if a.paired_raw:
            raw_bp=world.get_blueprint_library().find('sensor.lidar.ray_cast')
            for key,value in dict(sensor_tick='0.0',rotation_frequency='20',channels='32',range='40',points_per_second='64000').items():raw_bp.set_attribute(key,value)
            raw_sensor=world.spawn_actor(raw_bp,carla.Transform(carla.Location(z=2.2)),attach_to=ego);actors.append(raw_sensor);raw_sensor.listen(lambda m:raw_q.put((int(m.frame),float(m.timestamp),bytes(m.raw_data),pose_json(m.transform))))
        for arm in ('A','AA','B'):
            # B adds a stationary intervening actor; target/ego stay identical.
            blocker=spawn('vehicle.carlamotors.carlacola',positions[0]) if arm=='B' else None
            # One transition tick is not labelled; all captured ticks use current arm.
            # Dynamic commands are applied synchronously below, before two fixed ticks.
            world.tick()
            for j in range(a.steps):
                if dynamic:
                    desired=positions[j+1]
                    reply=client.apply_batch_sync([carla.command.ApplyTransform(target.id,desired)],False)
                    if len(reply)!=1 or reply[0].error:raise RuntimeError('dynamic target transform command failed')
                    world.tick() # fixed settling tick, not a labelled observation
                tick=world.tick();snap=world.get_snapshot()
                if tick!=snap.frame:raise RuntimeError('foreign tick')
                def snap_pose(actor):
                    ss=snap.find(actor.id)
                    if ss is None:raise RuntimeError('missing actor in measurement snapshot')
                    return pose_json(ss.get_transform())
                if dynamic:
                    target_pose=snap_pose(target);ego_pose=snap_pose(ego)
                    if binding and not pose_close(ego_pose,binding['plan']['ego_spawn_pose']):raise RuntimeError('ego snapshot differs from surveyed spawn pose')
                    if not pose_close(target_pose,pose_json(desired)):raise RuntimeError(f'dynamic target snapshot differs from command at {arm}:{j}; refuse capture')
                    sem_pose=snap_pose(sensor);raw_pose=snap_pose(raw_sensor)
                f,t,raw,transform=take(q,buf,tick)
                r=semantic_ray_hits(expected_frame=tick,expected_time=snap.timestamp.elapsed_seconds,frame=f,timestamp=t,raw=raw,actor_ids=[target.id]+([blocker.id] if blocker else []));r.update(arm=arm,step=j,sensor_transform=transform)
                if r['status']=='ALIGNED_SEMANTIC_RAYS':r['file']=f'semantic_{tick}.bin';(a.output/r['file']).write_bytes(raw)
                # Target identity/pose is stored as offline teacher metadata, not public measurement features.
                record=dict(semantic_teacher_measurement=r,offline_teacher=dict(target_id=target.id,target_pose=target_pose if dynamic else pose_json(target.get_transform()),occluder_id=None if blocker is None else blocker.id,ego_pose=ego_pose if dynamic else pose_json(ego.get_transform())))
                if dynamic:record['offline_teacher'].update(target_pose=target_pose,ego_pose=ego_pose,snapshot_frame=tick,commanded_target_pose=pose_json(desired),semantic_snapshot_pose=sem_pose,raw_snapshot_pose=raw_pose,target_bbox=bbox_json(target),ego_bbox=bbox_json(ego),occluder_bbox=bbox_json(blocker) if blocker else None,occluder_pose=snap_pose(blocker) if blocker else None,scripted_target_distance_m=distances[j])
                if dynamic and (spawn_index is not None or blocker_offset!=0 or blocker_distance!=9):
                    record['offline_teacher']['commanded_blocker_pose']=pose_json(positions[0]) if blocker else None
                    if blocker and not pose_close(record['offline_teacher']['occluder_pose'],record['offline_teacher']['commanded_blocker_pose']):raise RuntimeError('blocker snapshot differs from requested pose')
                if a.paired_raw:
                    from rampd_core.public_lidar_clusters import lidar_cluster_frame
                    rf,rt,rb,rpose=take(raw_q,raw_buf,tick);d=lidar_cluster_frame(rb,frame=rf,timestamp=rt,expected_frame=tick,expected_time=snap.timestamp.elapsed_seconds);d.update(measured_frame=rf,measured_timestamp_s=rt,sensor_transform=rpose)
                    if d['status']=='ALIGNED_RAW_MEASUREMENT':d['file']=f'raw_{tick}.bin';(a.output/d['file']).write_bytes(rb)
                    record['public_raw_measurement']=d
                if dynamic and (transform is None or rpose is None or not pose_close(transform,sem_pose) or not pose_close(rpose,raw_pose)):
                    raise RuntimeError(f'dynamic sensor snapshot differs from measurement at {arm}:{j}; refuse capture')
                rows.append(record)
        status=('ALIGNED_SCRIPTED_DYNAMIC_RAYS' if dynamic else 'ALIGNED_STATIC_RAY_HIT_TEACHER') if all(r['semantic_teacher_measurement']['status']=='ALIGNED_SEMANTIC_RAYS' for r in rows) else 'UNKNOWN_FRAME'
        if a.paired_raw and any(z['public_raw_measurement']['status']!='ALIGNED_RAW_MEASUREMENT' for z in rows):status='UNKNOWN_FRAME'
    finally:
        if sensor is not None:
            try:sensor.stop()
            except Exception as e:cleanup.append(str(e))
        if raw_sensor is not None:
            try:raw_sensor.stop()
            except Exception as e:cleanup.append(str(e))
        for actor in reversed(actors):
            try:
                if not actor.destroy():cleanup.append('actor destroy returned false')
            except Exception as e:cleanup.append(str(e))
        try:world.apply_settings(original)
        except Exception as e:cleanup.append(str(e))
        # Semantic IDs and hit targets themselves are offline teacher outputs.
        (a.output/'summary.json').write_text(json.dumps(dict(**(dict(motion_profile=profile,target_distances_m=distances,fixed_delta_s=.05,sample_delta_s=.1,capture_contract=CAPTURE_CONTRACT,**(dict(blocker_distance_m=blocker_distance,blocker_offset_m=blocker_offset,capture_geometry_version='EXPLICIT_SITE_AND_BLOCKER_V1') if spawn_index is not None or blocker_distance!=9 or blocker_offset!=0 else {})) if dynamic else {}),**(dict(site_survey_binding=binding) if binding else {}),scope='SCRIPTED_DYNAMIC_SEMANTIC_RAYS_NOT_DETECTION' if dynamic else 'STATIC_SEMANTIC_RAY_TEACHER_NOT_DETECTION',status=status,map=world.get_map().name,source=source,site=site,rows=rows,paired_raw=a.paired_raw,cleanup_errors=cleanup,formal_sc=False,training_allowed=False,online_allowed=False),indent=2,allow_nan=False))
    if cleanup or status!=('ALIGNED_SCRIPTED_DYNAMIC_RAYS' if dynamic else 'ALIGNED_STATIC_RAY_HIT_TEACHER'):raise SystemExit(4)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--expected-map',default='Town06_Opt');p.add_argument('--steps',type=int,default=8);p.add_argument('--spawn-index',type=int);p.add_argument('--site-survey',type=Path);p.add_argument('--blocker-distance-m',type=float,default=9.);p.add_argument('--blocker-offset-m',type=float,default=0.);p.add_argument('--paired-raw',action='store_true');p.add_argument('--motion-profile',choices=('static','approach','depart'),default='static');p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with Path('/tmp/rampd_carla_a59_1_port_'+str(a.port)+'.lock').open('a+') as fd:
    fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
