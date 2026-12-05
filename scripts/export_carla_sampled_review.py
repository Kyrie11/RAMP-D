#!/usr/bin/env python3
"""One raw CARLA receipt -> auditable sampled geometry supervision.
No interval interpolation, permission, causal claim, or broad training license.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from shapely.geometry import MultiPoint,Polygon
from rampd_core.learning.resource_sequence_contract import sequence_receipt
from rampd_core.datasets.split_manifest import canonical_digest

def run(source,out):
 p=source/'state_logs.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text());h=hashlib.sha256(p.read_bytes()).hexdigest()
 if h!=s['sha256'] or d['cleanup_errors'] or d['status']!='CAPTURED_STATE_LOGS' or d['scope']!='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION':raise ValueError('receipt')
 polygons={r:Polygon(z) for r,z in d['resource_polygons'].items()};rows=[];seen=set()
 for ep in d['episodes']:
  fs,rr=ep['frames'],ep['offline_records'];arm=ep['arm']
  if arm in seen or len(fs)!=len(rr) or len(fs)<2:raise ValueError('episode identity')
  seen.add(arm);ts=[f['time_s'] for f in fs]
  if any(abs(b-a-.1)>1e-5 for a,b in zip(ts,ts[1:])) or any(f['time_s']!=r['time_s'] for f,r in zip(fs,rr)) or any(b['frame']!=a['frame']+1 for a,b in zip(rr,rr[1:])):raise ValueError('clock')
  for actor in ('ego','target'):
   states=[next(z['state'] for z in f['actors'] if z['id']==actor) for f in fs];hulls=[MultiPoint(next(z['projected_vertices'] for z in r['offline_geometry'] if z['id']==actor)).convex_hull for r in rr]
   for name,poly in polygons.items():
    if not poly.is_valid or poly.area<=0 or any(g.area<=0 for g in hulls):raise ValueError('geometry')
    bits=[bool(g.intersects(poly)) for g in hulls];row=dict(schema='rampd.carla.sampled.review.v1',family='same_site:'+h,arm=arm,actor=actor,resource=name,source_sha256=h,clock=ts,states=states,resource_polygon=d['resource_polygons'][name],sampled_occupancy=bits,sampled_known=[True]*len(bits),events=sequence_receipt(bits),scope='ORACLE_SAMPLED_GEOMETRY_ONLY',continuous_occupancy=None,training_allowed=False,physical_authorization=False,formal_sc=False);row['digest']=canonical_digest(row);rows.append(row)
 out.mkdir(parents=True,exist_ok=False);p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));s=dict(scope='SCOPED_SAMPLE_LABEL_REVIEW_NOT_GENERAL_TRAINING',rows=len(rows),sampled_labels=sum(len(r['clock']) for r in rows),reentry_positive=sum(r['events']['reentry_allowed']==[True] for r in rows),source_sha256=h,rows_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),independent_sites=1,continuous_labels=0,training_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
