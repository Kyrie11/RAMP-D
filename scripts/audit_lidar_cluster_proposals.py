#!/usr/bin/env python3
"""Replay real captured semantic rays stripped of IDs/tags, then offline association.
No standard-LiDAR detection or tracking claim. Fixed config, one historical family.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
from rampd_core.public_frame_contract import semantic_ray_hits
from rampd_core.public_lidar_clusters import cluster_points

def run(source,out):
 s=json.loads((source/'summary.json').read_text());rows=[];dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('cos','<f4'),('id','<u4'),('tag','<u4')]);out.mkdir(parents=True,exist_ok=False)
 for q in s['rows']:
    m=q['semantic_teacher_measurement'];t=q['offline_teacher'];ids=[t['target_id']]+([t['occluder_id']] if t['occluder_id'] is not None else []);raw=(source/m['file']).read_bytes();ref=semantic_ray_hits(expected_frame=m['frame'],expected_time=m['time_s'],frame=m['measured_frame'],timestamp=m['measured_timestamp_s'],raw=raw,actor_ids=ids)
    if any(m.get(k)!=v for k,v in ref.items()):raise ValueError('semantic replay')
    a=np.frombuffer(raw,dtype=dt);xyz=np.stack([a[k] for k in ('x','y','z')],axis=1).copy();clusters=cluster_points(xyz)
    # Only after proposals are constructed do semantic IDs enter association.
    assoc={}
    for i in ids:
        hit=int((a['id']==i).sum());best=max((int((a['id'][z['point_indices']]==i).sum()) for z in clusters),default=0);associated=any(int((a['id'][z['point_indices']]==i).sum())>=3 and float((a['id'][z['point_indices']]==i).mean())>=.5 for z in clusters) if hit else None
        assoc[str(i)]=dict(semantic_hit_count=hit,max_cluster_hits=best,associated_cluster=associated)
    rows.append(dict(arm=m['arm'],step=m['step'],frame=m['frame'],source_sha256=ref['sha256'],public_xyz_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),public_clusters=clusters,offline_association=assoc,target_associated=assoc[str(ids[0])]['associated_cluster'],target_hit_count=assoc[str(ids[0])]['semantic_hit_count'],support_update_allowed=False,formal_sc=False,online_allowed=False,training_allowed=False))
 p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));report=dict(scope='STRIPPED_SEMANTIC_XYZ_CLUSTER_PROPOSALS_NOT_STANDARD_LIDAR_DETECTION',frames=len(rows),unique_xyz=len({r['public_xyz_sha256'] for r in rows}),independent_families=1,arms={a:dict(frames=sum(r['arm']==a for r in rows),target_associated=sum(r['arm']==a and r['target_associated'] is True for r in rows),target_known_unassociated=sum(r['arm']==a and r['target_associated'] is False for r in rows),target_unknown=sum(r['arm']==a and r['target_associated'] is None for r in rows),mean_clusters=float(np.mean([len(r['public_clusters']) for r in rows if r['arm']==a]))) for a in ('A','AA','B')},rows_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),standard_lidar_detection_labels=0,tracking_labels=0,training_allowed=False,formal_sc=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
