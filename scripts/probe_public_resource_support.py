#!/usr/bin/env python3
"""Replay public observation delays into conditional resource-support tubes.
Declared speed/dimension bounds are hypothetical, not inferred physical bounds.
Offline truth is used exclusively to check sampled contact coverage.
"""
import argparse,json,hashlib,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from rampd_core.public_reachability import public_resource_support
from shapely.geometry import MultiPoint,Polygon

def run(source):
 p=source/'state_logs.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'] and not d['cleanup_errors']
 rows=[];resources=d['resource_polygons'];polys={r:Polygon(z) for r,z in resources.items()}
 for e in d['episodes']:
  fs=e['frames'];rs=e['offline_records'];roster=('ego','target')
  # Fixed declared envelope, NOT calibrated from this receipt.
  bounds={i:dict(center_speed_cap_mps=12.,measurement_radius_m=.05,dimensions_upper_m=[6.,3.,3.],basis='HYPOTHETICAL_ISOLATED_TEST_DOMAIN') for i in roster}
  for mode in ('immediate','delay','occluded'):
   reg=PublicTrackRegistry();packets=[]
   for k,f in enumerate(fs):
    for a in f['actors']:
     if a['id']=='target' and mode=='occluded' and 30<=k<70:continue
     t=f['time_s'];packets.append(dict(source_time_s=t,received_time_s=t+(.2 if mode=='delay' and a['id']=='target' else 0.),actor=a,channel='EGO_LOCALIZATION' if a['id']=='ego' else 'DECLARED_VISIBILITY'))
   for k in (10,35,60,80):
    if k+10>=len(fs):continue
    t=fs[k]['time_s'];reg.update(packets,t);tracks=reg.snapshot();start=Q(t);end=Q(fs[k+10]['time_s']);r=public_resource_support(tracks,resources,{'group':list(resources)},start,end,bounds,roster=roster,roster_complete=True,step=Q(1,2));unknown=public_resource_support(tracks,resources,{},start,end,bounds,roster=roster,roster_complete=False,step=Q(1,2));assert all(not any(z['clear'].values()) for z in unknown['slabs'])
    misses=0;tests=0
    for j in range(k,k+11):
     tm=Q(fs[j]['time_s']);cover=[z for z in r['slabs'] if Q(z['start'])<=tm<=Q(z['end'])];assert cover
     for x in rs[j]['offline_geometry']:
      h=MultiPoint(x['projected_vertices']).convex_hull
      for name,poly in polys.items():
       tests+=1
       if h.intersects(poly) and any(x['id'] not in z['possible_actors'][name] for z in cover):misses+=1
    rows.append(dict(arm=e['arm'],mode=mode,k=k,target_age=next(x['age_s'] for x in tracks if x['id']=='target'),tests=tests,misses=misses,conditional_clear_cells=sum(sum(z['clear'].values()) for z in r['slabs']),cells=sum(len(z['clear']) for z in r['slabs']),unknown_roster_clear_cells=0))
 return dict(scope='CONDITIONAL_DECLARED_BOUND_SAMPLED_COVERAGE_NOT_REAL_CONTINUOUS_CERTIFICATE',source_sha256=s['sha256'],queries=len(rows),sample_checks=sum(x['tests'] for x in rows),sample_misses=sum(x['misses'] for x in rows),rows=rows,physical_authorization=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'})
