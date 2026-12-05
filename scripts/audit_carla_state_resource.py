#!/usr/bin/env python3
"""Replay projected actual CARLA box geometry and check target-state adapter.
No continuous clearance, perception or planner-control authorization."""
import argparse,json,hashlib,math,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from shapely.geometry import Polygon,MultiPoint
from rampd_core.learning.public_track_inputs import build_track_inputs
from rampd_core.learning.resource_sequence_contract import sequence_receipt

def run(source,out):
 p=source/'state_logs.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text())
 if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['status']!='CAPTURED_STATE_LOGS' or d['mode']!='ORACLE_STATE_BASELINE':raise ValueError('source identity/scope')
 P={r:Polygon(x) for r,x in d['resource_polygons'].items()};rows=[];stats=Counter();seen=set()
 for ep in d['episodes']:
  fs=ep['frames'];rs=ep['offline_records'];arms=ep['arm'];
  if arms in seen or not fs or len(fs)!=len(rs):raise ValueError('episode roster')
  seen.add(arms);bits={(i,r):[] for i in ('ego','target') for r in P};last=None
  for k,(f,rec) in enumerate(zip(fs,rs)):
   if f['time_s']!=rec['time_s'] or last is not None and (rec['frame']!=last+1 or abs(f['time_s']-fs[k-1]['time_s']-.1)>1e-5):raise ValueError('snapshot clock')
   last=rec['frame'];geo={z['id']:z for z in rec['offline_geometry']};
   if set(geo)!={'ego','target'} or {z['id'] for z in f['actors']}!=set(geo):raise ValueError('snapshot identity')
   x,m=build_track_inputs(fs[max(0,k-10):k+1],'ego',d['map_segments'],mode=d['mode'],cutoff_time_s=f['time_s']);stats['adapter_queries']+=1;stats['full_history_queries']+=int(m['missing_history_slots']==0)
   for a in f['actors']:
    i=a['id'];hull=MultiPoint(geo[i]['projected_vertices']).convex_hull;px,py,h,vx,vy,L,W=a['state'];c,si=math.cos(h),math.sin(h);proxy=Polygon([(px+c*l-si*w,py+si*l+c*w) for l,w in ((-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2))]);
    for r,poly in P.items():
     actual=bool(hull.intersects(poly));pred=bool(proxy.intersects(poly));bits[i,r].append(actual);stats['sampled_contacts']+=1;stats['planar_proxy_mismatch']+=int(actual!=pred)
  for (i,r),b in bits.items():
   z=sequence_receipt(b);rows.append(dict(arm=arms,actor=i,resource=r,contact=b,**z));stats['first_exit_events']+=int(z['first_exit_allowed'][0]>0);stats['end_occupied']+=int(b[-1]);stats['first_enter_events']+=int(any(not a and b for a,b in zip(b,b[1:])));stats['reentry_events']+=int(z['reentry_allowed'][0])
  stats['simultaneous_distinct_actors_in_same_resource_samples']+=sum(all(bits[i,r][j] for i in ('ego','target')) for j in range(len(fs)) for r in P)
  stats['group_two_distinct_actors_samples']+=sum(all(any(bits[i,r][j] for r in P) for i in ('ego','target')) for j in range(len(fs)))
 out.write_text(json.dumps(dict(scope='CARLA_SAMPLED_PROJECTED_BOX_ORACLE_REVIEW',source_scope=d['scope'],source_sha256=s['sha256'],stats=dict(stats),rows=rows,formal_sc=False,online_allowed=False,training_allowed=False),indent=2));return stats
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
