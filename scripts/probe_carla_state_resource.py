#!/usr/bin/env python3
"""CARLA isolated target-state/geometry experiment. Oracle actor state is NOT
public perception or a planner authority. Ego stationary; no planner control.
Dynamic target actuated in physics mode, or prescribed poses in geometry mode.
"""
import argparse,fcntl,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.carla_map_identity import require_map
from a60_carla_actor_trials import survey_sites,world_provenance


def run(a):
 if not a.confirm_isolated_world or not a.confirm_exclusive_tick or not 30<=a.steps<=150:raise ValueError('isolated world and bounded run required')
 import carla
 client=carla.Client(a.host,a.port);client.set_timeout(20.);world=client.get_world();require_map(world.get_map().name,a.expected_map)
 if not client.get_server_version().startswith('0.9.16') or world.get_settings().synchronous_mode or any(z.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for z in world.get_actors()):raise ValueError('empty asynchronous 0.9.16 world required')
 pose,site=survey_sites(world,carla,exhaustive=False,require_start_identity=True)
 if pose is None:raise RuntimeError('no straight site')
 wp=world.get_map().get_waypoint(pose.location);way=[]
 for d in (0.,18.,24.,27.,30.,34.,60.,80.):
  p=wp if d==0 else next(iter(wp.next(d)),None)
  if p is None or (d and len(wp.next(d))!=1) or p.is_junction or p.road_id!=wp.road_id or p.lane_id!=wp.lane_id:raise RuntimeError('straight route contract')
  way.append(p)
 a.output.mkdir(parents=True,exist_ok=False);original=world.get_settings();source=world_provenance(world);actors=[];episodes=[];cleanup=[];status='INCOMPLETE';ego=None
 def xy(loc):return [float(loc.x),-float(loc.y)]  # CARLA handedness -> mathematical world frame
 origin=xy(wp.transform.location);yaw=-math.radians(wp.transform.rotation.yaw);u=[math.cos(yaw),math.sin(yaw)];v=[-u[1],u[0]]
 def point(s,y):return [origin[i]+s*u[i]+y*v[i] for i in range(2)]
 polygons={r:[point(s,y) for s,y in [(lo,-1.8),(hi,-1.8),(hi,1.8),(lo,1.8)]] for r,lo,hi in [('r1',24.,27.),('r2',30.,34.)]}
 mapseg=[dict(id='lane',kind='lane',start=point(0.,0.),end=point(80.,0.),successors=0,predecessors=0),*[dict(id=f'edge{i}',kind='road_edge',start=point(0.,y),end=point(80.,y),successors=0,predecessors=0) for i,y in enumerate((-1.8,1.8))]]
 def spawn(p):
  obj=world.try_spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'),p)
  if obj is None:raise RuntimeError('spawn failed')
  actors.append(obj);return obj
 def actor_record(obj,snap,identity):
  s=snap.find(obj.id)
  if s is None:raise ValueError('missing snapshot actor')
  t=s.get_transform();vv=s.get_velocity();bb=obj.bounding_box;vertices=bb.get_world_vertices(t);pts=[xy(q) for q in vertices];center=[sum(z[i] for z in pts)/len(pts) for i in range(2)]
  # Planar box proxy is exact for a horizontal yaw-only box; the 8 projected
  # vertices remain separate offline geometry evidence when pitch/roll vary.
  psi=-math.radians(t.rotation.yaw+bb.rotation.yaw)
  state=center+[psi,float(vv.x),-float(vv.y),2*float(bb.extent.x),2*float(bb.extent.y)]
  return dict(id=identity,category='vehicle',state=state),dict(id=identity,projected_vertices=pts,pitch_deg=t.rotation.pitch,roll_deg=t.rotation.roll,box_pitch_deg=bb.rotation.pitch,box_roll_deg=bb.rotation.roll)
 try:
  settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.1;settings.substepping=True;settings.max_substep_delta_time=.01;settings.max_substeps=10;world.apply_settings(settings)
  ego=spawn(pose);ego.set_simulate_physics(False)
  for arm in ('drive','brake_restart','slow'):
   q0=way[1].transform;p=carla.Transform(carla.Location(x=q0.location.x,y=q0.location.y,z=q0.location.z+.3),carla.Rotation(pitch=q0.rotation.pitch,yaw=q0.rotation.yaw,roll=q0.rotation.roll));target=spawn(p);target.set_simulate_physics(not a.scripted);frames=[];records=[]
   for j in range(a.steps):
    throttle=.18 if arm=='slow' else .28;brake=0.
    if arm=='brake_restart' and a.steps//3<=j<2*a.steps//3:throttle=0.;brake=.25
    if a.scripted:
     # Only for resource geometry/clock smoke: do not treat these as dynamic
     # trajectories or use reported instantaneous velocities as physical truth.
     progress=18.+(.3 if arm=='slow' else .5)*j
     if arm=='brake_restart':progress=18.+.5*(min(j,a.steps//3)+max(0,j-2*a.steps//3))
     q=point(progress,0.);target.set_transform(carla.Transform(carla.Location(x=q[0],y=-q[1],z=p.location.z),carla.Rotation(yaw=wp.transform.rotation.yaw)))
    else:target.apply_control(carla.VehicleControl(throttle=throttle,brake=brake,steer=0.))
    tick=world.tick();snap=world.get_snapshot()
    if tick!=snap.frame:raise RuntimeError('foreign tick')
    e,et=actor_record(ego,snap,'ego');b,bt=actor_record(target,snap,'target');tm=float(snap.timestamp.elapsed_seconds);frames.append(dict(time_s=tm,actors=[e,b]));records.append(dict(frame=tick,time_s=tm,offline_geometry=[et,bt],applied_target_command=dict(throttle=throttle,brake=brake) if not a.scripted else None))
    along=sum((b['state'][i]-origin[i])*u[i] for i in range(2))
    if not 8.<along<90.:break # bounded experiment; retain actual prefix
   episodes.append(dict(arm=arm,frames=frames,offline_records=records))
   if not target.destroy():raise RuntimeError('target destroy')
   actors.remove(target);world.tick()
  status='CAPTURED_STATE_LOGS'
 finally:
  for obj in reversed(actors):
   try:
    if not obj.destroy():cleanup.append('destroy returned false')
   except Exception as ex:cleanup.append(str(ex))
  try:world.apply_settings(original)
  except Exception as ex:cleanup.append(str(ex))
  p=a.output/'state_logs.json';p.write_text(json.dumps(dict(scope='CARLA_SCRIPTED_GEOMETRY_ORACLE' if a.scripted else 'CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION',status=status,mode='ORACLE_STATE_BASELINE',map=world.get_map().name,source=source,site=site,step_s=.1,map_segments=mapseg,resource_polygons=polygons,episodes=episodes,cleanup_errors=cleanup,formal_sc=False,online_allowed=False),allow_nan=False));(a.output/'summary.json').write_text(json.dumps(dict(status=status,episodes=len(episodes),frames=sum(len(z['frames']) for z in episodes),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),cleanup_errors=cleanup),indent=2))
 if cleanup or status!='CAPTURED_STATE_LOGS':raise SystemExit(4)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--expected-map',default='Town06_Opt');p.add_argument('--steps',type=int,default=100);p.add_argument('--scripted',action='store_true');p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with Path('/tmp/rampd_carla_a59_1_port_'+str(a.port)+'.lock').open('a+') as fd:
  fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
