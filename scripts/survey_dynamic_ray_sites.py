#!/usr/bin/env python3
"""Read-only eligible CARLA spawn roster, using the actual ray capture gate."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from a60_carla_actor_trials import world_provenance
from rampd_core.carla_map_identity import require_map
from dynamic_ray_site_contract import VERSION,OFFSETS,PROFILES,preflight,plan_json,config_key

def run(host,port,expected_map,out):
    import carla
    c=carla.Client(host,port);c.set_timeout(20.);w=c.get_world();require_map(w.get_map().name,expected_map)
    if not c.get_server_version().startswith('0.9.16') or w.get_settings().synchronous_mode or any(a.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for a in w.get_actors()):raise ValueError('requires idle asynchronous CARLA 0.9.16 world')
    source=world_provenance(w)
    if not source.get('opendrive_sha256'):raise ValueError('missing map fingerprint')
    roads={};rejected=[];reasons={};steps=20;distance=9.
    for i in range(len(w.get_map().get_spawn_points())):
        plans={}
        try:
            for profile in PROFILES:
                for offset in OFFSETS:
                    pose,rep,_,positions=preflight(w,carla,i,profile,steps,distance,offset)
                    plans[config_key(profile,offset)]=plan_json(pose,positions)
        except ValueError as e:
            rejected.append(i);reasons[str(i)]=str(e);continue
        x=rep['chosen_waypoint'];roads.setdefault(str(x['road_id']),[]).append(dict(spawn_index=i,waypoint=x,projection=rep['chosen_start_projection_audit'],plans=plans))
    result=dict(contract=VERSION,scope='ELIGIBLE_SPAWN_ROAD_GROUPS_NOT_CAPTURE_OR_SAFETY',map=w.get_map().name,server_version=c.get_server_version(),source=source,steps=steps,blocker_distance_m=distance,profiles=list(PROFILES),offsets=list(OFFSETS),road_groups=roads,rejected_spawn_indices=rejected,rejection_reasons=reasons,training_allowed=False,formal_sc=False)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--expected-map',default='Town06_Opt');p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.host,a.port,a.expected_map,a.output);print('eligible road groups:',len(r['road_groups']))
    for road,sites in r['road_groups'].items():
        print(f'road_id={road}: '+', '.join(f"IDX={s['spawn_index']} (x={s['waypoint']['x_m']:.2f}, y={s['waypoint']['y_m']:.2f})" for s in sites))
    print('Use actual IDX above, not road group count. Rejected indices:',r['rejected_spawn_indices'])
