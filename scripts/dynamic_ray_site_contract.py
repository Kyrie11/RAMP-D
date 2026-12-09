"""Shared read-only geometric preflight for CARLA ray survey and capture.
Retains the existing 110 m lane gate; no physical clearance certification.
"""
import hashlib,json,math
from pathlib import Path
from a60_carla_actor_trials import survey_sites
from rampd_core.carla_map_identity import map_key
from export_dynamic_ray_views import pose_close

VERSION='RAY_SITE_PREFLIGHT_V2'
OFFSETS=(0.,1.25,2.5)
PROFILES=('approach','depart')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pose_json(t):return {k:float(getattr(t.location,k)) for k in ('x','y','z')} | {k:float(getattr(t.rotation,k)) for k in ('pitch','yaw','roll')}
def target_distances(profile,steps):
    if not 2<=steps<=20 or profile not in (*PROFILES,'static'):raise ValueError('invalid ray schedule')
    return [18.]*steps if profile=='static' else [22.-.3*j for j in (range(steps) if profile=='approach' else reversed(range(steps)))]

def geometry(world,carla,pose,site,profile,steps,distance,offset):
    """Check the exact requested waypoints, not merely the coarse 5m trace."""
    w=world.get_map().get_waypoint(pose.location,project_to_road=True,lane_type=carla.LaneType.Driving)
    identity=lambda q:(int(q.road_id),int(q.section_id),int(q.lane_id))
    wanted=site['chosen_waypoint']
    if w is None or w.is_junction or identity(w)!=(wanted['road_id'],wanted['section_id'],wanted['lane_id']) or w.lane_type!=carla.LaneType.Driving:raise ValueError('START_LANE_IDENTITY_MISMATCH')
    distances=target_distances(profile,steps);positions=[]
    for d in [distance]+(distances if profile!='static' else [18.]):
        nxt=w.next(d)
        if len(nxt)!=1:raise ValueError(f'NONUNIQUE_NEXT_AT_{d:.3f}m count={len(nxt)}')
        v=nxt[0]
        # Preserve the original capture requirement: same road and lane, not
        # necessarily the same OpenDRIVE section after advancing along the road.
        if v.is_junction or v.lane_type!=carla.LaneType.Driving or (v.road_id,v.lane_id)!=(w.road_id,w.lane_id):raise ValueError(f'ROAD_LANE_OR_JUNCTION_AT_{d:.3f}m')
        t=v.transform; yaw=math.radians(t.rotation.yaw);shift=offset if not positions else 0.
        p=carla.Transform(carla.Location(x=t.location.x-math.sin(yaw)*shift,y=t.location.y+math.cos(yaw)*shift,z=t.location.z+.3),t.rotation)
        if not all(math.isfinite(x) for x in pose_json(p).values()):raise ValueError('NONFINITE_RAY_POSE')
        positions.append(p)
    return distances,positions

def preflight(world,carla,index,profile,steps,distance,offset):
    pose,site=survey_sites(world,carla,exhaustive=False,require_start_identity=True,spawn_index=index)
    if pose is None:
        raise ValueError(f'NO_ELIGIBLE_LANE spawn_index={index}; lane_reasons={site["rejection_counts"]}; projection_reasons={site["projected_start_rejections"]}; top={site["top_candidate_waypoints"]}')
    distances,positions=geometry(world,carla,pose,site,profile,steps,distance,offset)
    return pose,site,distances,positions

def plan_json(pose,positions):return dict(ego_spawn_pose=pose_json(pose),blocker_pose=pose_json(positions[0]),target_poses=[pose_json(x) for x in positions[1:]])
def config_key(profile,offset):return f'{profile}:{float(offset):g}'

def eligible_entry(survey,index):
    hits=[x for road,sites in survey['road_groups'].items() for x in sites if x['spawn_index']==index]
    if len(hits)!=1:raise ValueError(f'IDX={index} is not a unique eligible spawn_index; eligible indices={[x["spawn_index"] for sites in survey["road_groups"].values() for x in sites]}; road group count is not an index')
    return hits[0]

def bind_survey(path,world,source,index,site,profile,steps,distance,offset,plan):
    p=Path(path);raw=p.read_bytes();survey=json.loads(raw)
    if survey.get('contract')!=VERSION:raise ValueError('site survey must be regenerated with V2')
    if map_key(survey['map'])!=map_key(world.get_map().name) or not source.get('opendrive_sha256') or survey['source']['opendrive_sha256']!=source['opendrive_sha256']:raise ValueError('survey/capture map fingerprint mismatch')
    if (steps,distance)!=(survey['steps'],survey['blocker_distance_m']):raise ValueError('survey/capture schedule mismatch')
    entry=eligible_entry(survey,index);expected=entry['plans'].get(config_key(profile,offset))
    if expected is None or entry['waypoint']!=site['chosen_waypoint'] or entry['projection']!=json.loads(json.dumps(site['chosen_start_projection_audit'])):raise ValueError('survey/capture site or condition mismatch')
    if not same_plan(expected,plan):raise ValueError('survey/capture commanded pose plan mismatch')
    return dict(contract=VERSION,survey_sha256=hashlib.sha256(raw).hexdigest(),spawn_index=index,plan=plan)

def same_plan(a,b):
    return (pose_close(a['ego_spawn_pose'],b['ego_spawn_pose']) and pose_close(a['blocker_pose'],b['blocker_pose']) and len(a['target_poses'])==len(b['target_poses']) and all(pose_close(x,y) for x,y in zip(a['target_poses'],b['target_poses'])))
