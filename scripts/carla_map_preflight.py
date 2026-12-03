#!/usr/bin/env python3
"""Read-only current/available map audit. Optional deliberate switch of an
isolated idle CARLA world; never relax the existing site gate automatically."""
import argparse,json
from pathlib import Path

def main(a):
    import carla
    from a60_carla_actor_trials import survey_sites
    client=carla.Client(a.host,a.port);client.set_timeout(a.timeout);world=client.get_world();maps=sorted(client.get_available_maps());before=world.get_map().name
    if a.load_map:
        if not a.confirm_isolated_world or not a.confirm_exclusive_tick:raise ValueError('map switch requires both isolation confirmations')
        if world.get_settings().synchronous_mode or any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('refuse map switch in active/synchronous world')
        if a.load_map not in maps:raise ValueError('use exact map ID from read-only available_maps')
        world=client.load_world(a.load_map)
    _,site=survey_sites(world,carla,spacing_m=2.,exhaustive=True,require_start_identity=True)
    out=dict(status='MAP_SITE_REVIEW_ONLY',server_version=client.get_server_version(),available_maps=maps,previous_map=before,current_map=world.get_map().name,site=site,formal_sc=False,training_allowed=False)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in out.items() if k!='site'},indent=2));print('usable sites:',site['projected_start_usable_candidates'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--timeout',type=float,default=120.);p.add_argument('--output',type=Path,required=True);p.add_argument('--load-map');p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');main(p.parse_args())
