#!/usr/bin/env python3
"""Dedicated CARLA stationary raw LiDAR clock smoke, not object labels or calibration."""
import argparse,json,queue,sys,hashlib,time,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.public_frame_contract import lidar_public_frame
from rampd_core.carla_map_identity import require_map
from a60_carla_actor_trials import survey_sites,world_provenance

def _run(a):
    if not a.confirm_isolated_world or not a.confirm_exclusive_tick or not 2<=a.steps<=40:raise ValueError('explicit isolated world/exclusive tick and bounded steps required')
    import carla
    client=carla.Client(a.host,a.port);client.set_timeout(20.);world=client.get_world();require_map(world.get_map().name,a.expected_map)
    if not client.get_server_version().startswith('0.9.16') or world.get_settings().synchronous_mode:raise RuntimeError('requires CARLA 0.9.16 idle asynchronous world')
    if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('world not empty')
    pose,site=survey_sites(world,carla,exhaustive=False,require_start_identity=True)
    if pose is None:raise RuntimeError('no eligible site')
    a.output.mkdir(parents=True,exist_ok=False);original=world.get_settings();before=world_provenance(world);actors=[];sensor=None;rows=[];q=queue.Queue();buffer={};status='INCOMPLETE';cleanup=[]
    try:
        settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;world.apply_settings(settings)
        ego=world.try_spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'),pose)
        if ego is None:raise RuntimeError('ego spawn failed')
        actors.append(ego);ego.apply_control(carla.VehicleControl(brake=1.,hand_brake=True))
        bp=world.get_blueprint_library().find('sensor.lidar.ray_cast');bp.set_attribute('sensor_tick','0.0');bp.set_attribute('rotation_frequency','20');bp.set_attribute('channels','16');bp.set_attribute('range','40');bp.set_attribute('points_per_second','32000')
        sensor=world.spawn_actor(bp,carla.Transform(carla.Location(z=2.2)),attach_to=ego);actors.append(sensor);sensor.listen(lambda m:q.put((int(m.frame),float(m.timestamp),bytes(m.raw_data))))
        for j in range(a.steps):
            tick=world.tick();snap=world.get_snapshot()
            if int(snap.frame)!=int(tick):raise RuntimeError('foreign tick or stale snapshot')
            frame=None;stamp=None;raw=None;until=time.monotonic()+3
            if tick in buffer:frame,stamp,raw=buffer.pop(tick)
            while raw is None and time.monotonic()<until:
                try:f,t,b=q.get(timeout=max(.001,until-time.monotonic()))
                except queue.Empty:break
                if f<tick:continue
                if f>tick:
                    if f in buffer:raise RuntimeError('duplicate future frame')
                    buffer[f]=(f,t,b);continue
                frame,stamp,raw=f,t,b;break
            r=lidar_public_frame(expected_frame=int(tick),expected_time=float(snap.timestamp.elapsed_seconds),frame=frame,timestamp=stamp,raw=raw)
            r.update(measured_frame=frame,measured_timestamp_s=stamp)
            if r['status']=='ALIGNED_RAW_MEASUREMENT':
                name=f'lidar_{tick}.bin';(a.output/name).write_bytes(raw);r['file']=name
            rows.append(r)
        status='RAW_SENSOR_CLOCK_SMOKE_PASS' if all(r['status']=='ALIGNED_RAW_MEASUREMENT' for r in rows) else 'RAW_SENSOR_CLOCK_SMOKE_UNKNOWN'
    finally:
        if sensor is not None:
            try:sensor.stop()
            except Exception as e:cleanup.append(str(e))
        for actor in reversed(actors):
            try:
                if not actor.destroy():cleanup.append('actor destroy returned false')
            except Exception as e:cleanup.append(str(e))
        try:world.apply_settings(original)
        except Exception as e:cleanup.append(str(e))
        r=dict(scope='STATIONARY_CARLA_RAW_LIDAR_NO_DETECTION_OR_REAL_WORLD_CALIBRATION',status=status,map=world.get_map().name,source=before,site=site,sensor_contract=dict(relative_mount_xyz_m=[0.,0.,2.2],channels=16,range_m=40,rotation_hz=20,points_per_second=32000,fixed_delta_s=.05),rows=rows,cleanup_errors=cleanup,observation_detection_labels=0,formal_sc=False,training_allowed=False,online_allowed=False)
        (a.output/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(status,len(rows),cleanup)
    if cleanup or status!='RAW_SENSOR_CLOCK_SMOKE_PASS':raise SystemExit(4)
def run(a):
    with Path('/tmp/rampd_carla_a59_1_port_'+str(a.port)+'.lock').open('a+') as fd:
        fcntl.flock(fd.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(a)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--expected-map',default='Town06_Opt');p.add_argument('--steps',type=int,default=12);p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');p.add_argument('--output',type=Path,required=True);run(p.parse_args())
