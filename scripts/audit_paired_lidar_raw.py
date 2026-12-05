#!/usr/bin/env python3
"""Independent ordinary/semantic LiDAR clock and bytes replay; no detector labels."""
import argparse,json,sys,hashlib
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.public_lidar_clusters import lidar_cluster_frame
from rampd_core.public_frame_contract import semantic_ray_hits

def run(source,out):
 s=json.loads((source/'summary.json').read_text());counts=Counter();unique={};last=-1
 if not s['paired_raw'] or s['cleanup_errors'] or s['scope']!='STATIC_SEMANTIC_RAY_TEACHER_NOT_DETECTION':raise ValueError('scope')
 for row in s['rows']:
  m=row['semantic_teacher_measurement'];r=row['public_raw_measurement'];t=row['offline_teacher'];f=m['frame'];arm=m['arm']
  if f<=last or r['frame']!=f or r['time_s']!=m['time_s'] or r['sensor_transform']!=m['sensor_transform'] or r['file']!=f'raw_{f}.bin' or m['file']!=f'semantic_{f}.bin':raise ValueError('pair identity')
  last=f;raw=(source/r['file']).read_bytes();semantic=(source/m['file']).read_bytes();ids=[t['target_id']]+([t['occluder_id']] if t['occluder_id'] is not None else [])
  got=lidar_cluster_frame(raw,frame=r['measured_frame'],timestamp=r['measured_timestamp_s'],expected_frame=f,expected_time=m['time_s']);teacher=semantic_ray_hits(expected_frame=f,expected_time=m['time_s'],frame=m['measured_frame'],timestamp=m['measured_timestamp_s'],raw=semantic,actor_ids=ids)
  if any(r.get(k)!=v for k,v in got.items()) or any(m.get(k)!=v for k,v in teacher.items()) or got['status']!='ALIGNED_RAW_MEASUREMENT' or teacher['status']!='ALIGNED_SEMANTIC_RAYS':raise ValueError('raw pair replay')
  counts[arm+'_frames']+=1;counts[arm+'_raw_points']+=got['point_count'];counts[arm+'_clusters']+=len(got['clusters']);counts[arm+'_target_hits']+=teacher['hit_counts'][str(ids[0])];unique.setdefault(arm,set()).add(got['measurement_sha256'])
 report=dict(scope='PAIRED_STATIC_MEASUREMENT_REPLAY_NOT_DETECTION',counts=dict(counts),raw_unique_by_arm={k:len(v) for k,v in unique.items()},raw_unique_all=len(set.union(*unique.values())),same_site_families=1,detection_labels=0,tracking_labels=0,online_allowed=False,formal_sc=False)
 out.write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
