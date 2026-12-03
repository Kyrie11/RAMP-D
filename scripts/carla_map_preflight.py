#!/usr/bin/env python3
"""Read-only current/available map audit. Optional deliberate switch of an
isolated idle CARLA world; never relax the existing site gate automatically."""
import argparse,json,sys,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from rampd_core.carla_map_identity import require_map,resolve_map

def main(a):
    import carla
    from a60_carla_actor_trials import survey_sites
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    client=carla.Client(a.host,a.port);client.set_timeout(a.timeout)
    lock=Path('/tmp/rampd_carla_a59_1_port_'+str(a.port)+'.lock')
    with lock.open('a+') as fd:
        fcntl.flock(fd.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        world=client.get_world();maps=sorted(client.get_available_maps());before=world.get_map().name
        requested=None
        if a.load_map:
            if not a.confirm_isolated_world or not a.confirm_exclusive_tick:raise ValueError('map switch requires both isolation confirmations')
            if world.get_settings().synchronous_mode or any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('refuse map switch in active/synchronous world')
            requested=resolve_map(a.load_map,maps)
            # Check conflicting user arguments before changing simulator state.
            require_map(requested,a.expected_map)
            client.load_world(requested)
            world=client.get_world()
            require_map(world.get_map().name,requested)
        require_map(world.get_map().name,a.expected_map)
        _,site=survey_sites(world,carla,spacing_m=2.,exhaustive=True,require_start_identity=True)
        current=client.get_world().get_map().name
        require_map(current,world.get_map().name)
        out=dict(status='MAP_SITE_REVIEW_ONLY',server_version=client.get_server_version(),available_maps=maps,previous_map=before,current_map=current,requested_map=requested,expected_map=a.expected_map,site=site,formal_sc=False,training_allowed=False)
        with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in out.items() if k!='site'},indent=2));print('usable sites:',site['projected_start_usable_candidates'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--timeout',type=float,default=120.);p.add_argument('--output',type=Path,required=True);p.add_argument('--load-map');p.add_argument('--expected-map');p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');main(p.parse_args())
