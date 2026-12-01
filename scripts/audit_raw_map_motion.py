#!/usr/bin/env python3
"""Source-level map/geometry/motion audit. No future route selection."""
import argparse,json,sys,math
from pathlib import Path
from itertools import islice
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import stream_records
from rampd_core.datasets.derived_supervision import raw_geometry_labels,raw_sampled_speed_rows
from rampd_core.datasets.public_map_context import temporal_lane_hypotheses
from rampd_core.datasets.incident_scenarios import enumerate_route_hypotheses,verify_route_source

def audit(records,out,limit):
    from shapely.geometry import Polygon,Point
    out.mkdir(parents=True,exist_ok=False);stats=Counter();rows=[];speed_rows=[]
    for r in islice(records,limit):
        q=raw_geometry_labels(r);s=r['scene'];m=s['manifest'];k=m['current_time_index'];ids={str(t['track_id']):t for t in s['tracks']};side=temporal_lane_hypotheses(r);assert side['static_map_digest']==q['static_map_digest'];stats['scenes']+=1
        if q['resource_polygon']:
            poly=Polygon(q['resource_polygon']);stats['resource_scenes']+=1
            for a in q['occupancy']:
                for j,val in enumerate(a['sampled_contact']):
                    if val is None:stats['unknown_contact']+=1;continue
                    st=ids[a['actor_id']]['states'][k+j];c,si=math.cos(st['heading']),math.sin(st['heading']);L,W=st['length']/2,st['width']/2;corners=[(st['x']+c*x-si*y,st['y']+si*x+c*y) for x,y in ((-L,-W),(L,-W),(L,W),(-L,W))];box=Polygon(corners)
                    # For simple closed polygons, boundary crossing or one polygon
                    # containing a vertex of the other is equivalent to contact.
                    contact=poly.boundary.intersects(box.boundary) or poly.covers(Point(corners[0])) or box.covers(Point(q['resource_polygon'][0]));assert contact==val;stats['known_contact']+=1;stats['positive_contact']+=val
        raw=list(raw_sampled_speed_rows(r));speed_rows.extend(raw);stats['speed_known']+=sum(x['known'] for x in raw);stats['speed_positive']+=sum(x['speed_drop_proxy'] is True for x in raw)
        for x in raw:
            t=ids[x['actor_id']]['states'];end=k+len(q['sample_times'])-1
            if x['known'] and end-5>k and t[end-5]['valid'] and all(math.isfinite(t[j][z]) for j in (end-5,end) for z in ('x','y')):
                sec=math.dist((t[end]['x'],t[end]['y']),(t[end-5]['x'],t[end-5]['y']))/(m['timestamps'][end]-m['timestamps'][end-5]);stats['comparable_speed_proxy']+=1;stats['secant_disagreement']+=(sec<=x['initial_speed_mps']-1)!=x['speed_drop_proxy']
        ego=next(t for t in s['tracks'] if t['is_sdc']);a=next(v for v in side['actors'] if v['actor_id']==str(ego['track_id']));lanes={str(p['feature_id']):p for p in s['map_context']['primitives'] if p['kind']=='lane'};paths=[]
        for c in a['lane_hypotheses']:
            p=lanes[c['lane_id']];candidate=dict(lane_id=c['lane_id'],centerline=[[v['x'],v['y']] for v in p['vertices']]);h=enumerate_route_hypotheses(r,candidate,max_lanes=8,max_paths=8);stats['route_roots']+=1;stats['unexplored_prefixes']+=h['unexplored_prefixes'];stats['rejected_edges']+=len(h['rejected_edges']);stats['depth_caps']+=h['depth_cap_reached']
            for path in h['paths']:
                assert verify_route_source(r,path)['ok'];stats['paths']+=1;stats['joins']+=len(path['route_joins']);paths.append(dict(root=c['lane_id'],lanes=[x['lane_id'] for x in path['route_segments']],length=path['centerline_length_m']))
        rows.append(dict(scene_id=m['scenario_id'],paths=paths,unique_navigation_intent_known=False))
    (out/'speed_rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in speed_rows));(out/'route_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(dict(stats,scope='NORMALIZED_SOURCE_GEOMETRY_REPLAY_NOT_PERCEPTION_OR_INTENT',formal_sc=False),indent=2));print(stats)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('audit must run without -O')
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--manifest',type=Path);g.add_argument('--inventory',type=Path);p.add_argument('--limit',type=int,default=5);p.add_argument('--output',type=Path,required=True);a=p.parse_args();records=stream_records(json.loads(a.manifest.read_text())) if a.manifest else json.loads(a.inventory.read_text())['records'];audit(records,a.output,a.limit)
