#!/usr/bin/env python3
"""Read-only eligible CARLA spawn roster for site-grouped dynamic observation.
Does not certify actual capture, road clearance, or train/dev generalization.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from a60_carla_actor_trials import survey_sites,world_provenance
from rampd_core.carla_map_identity import require_map

def run(host,port,expected_map,out):
    import carla
    c=carla.Client(host,port);c.set_timeout(20.);w=c.get_world();require_map(w.get_map().name,expected_map)
    if w.get_settings().synchronous_mode or any(a.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for a in w.get_actors()):raise ValueError('requires idle asynchronous world')
    roads={};rejected=[]
    for i in range(len(w.get_map().get_spawn_points())):
        pose,rep=survey_sites(w,carla,exhaustive=False,require_start_identity=True,spawn_index=i)
        if pose is None:rejected.append(i);continue
        x=rep['chosen_waypoint'];roads.setdefault(str(x['road_id']),[]).append(dict(spawn_index=i,waypoint=x,projection=rep['chosen_start_projection_audit']))
    result=dict(scope='ELIGIBLE_SPAWN_ROAD_GROUPS_NOT_CAPTURE_OR_SAFETY',source=world_provenance(w),road_groups=roads,rejected_spawn_indices=rejected,training_allowed=False,formal_sc=False)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--expected-map',default='Town06_Opt');p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.host,a.port,a.expected_map,a.output);print('eligible road groups:',len(r['road_groups']))
